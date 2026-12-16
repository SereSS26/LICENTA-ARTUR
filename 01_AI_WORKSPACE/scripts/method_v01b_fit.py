#!/usr/bin/env python3
"""METHOD VoI / step V-01b-fit: ``affine@z2``, ``sigma(tau)`` and ``sigma_bar`` on the V-01b capture (CPU only).

``coord/DECISIONS.md`` AMD-METHOD-V-01b (fit declared before the capture) + AMD-METHOD-V-01b-02 (the open choices of
audits #28 / #29, committed with this file **before** any statistic of ``Delta = g_2 - g_c`` is computed).

Inputs (all sha-pinned, read-only):

* the V-01b capture (``scripts/method_v01b_capture.py``, 242 DEV-synth v1 frames, 2 shards): worker JSONs, then the
  ``row-hist-z2`` and ``pairs`` files whose sha256 the worker JSONs record;
* the H-g1 result (``METHOD-H-g1-fit.json``): the ``affine_z`` fold fits (city ``c`` = fitted without ``c``) and the
  final fit (``g_METHOD``), and ``t* = -4.508`` (``g2_d1_oracle_resolution.load_t_star``, sha-pinned D0 output).

Per fold (leave one city out; city ``c`` gets parameters fitted without ``c``) and once on all cities (``final``,
the parameters V-01c applies to DEV-real):

* ``affine@z2``: the balanced logistic fit of H-g1 (``g_calib.fit("affine_z", n_z=1)``, ``pi == 0``) on the
  ``z = 2`` row histograms; balancing cells = ``ln tau(v; z=2)`` bins of the H-tau1c predicted-road horizon at
  ``z = 1`` (fallback 415.76), exactly H-g1's balancing rule (the top ``BAL`` bin is clipped at ``z = 2``: harmless).
* ``g_c`` = ``affine_z`` at ``z_low`` of the H-g1 fit of the same fold; ``t`` = ``affine_z`` at ``z = 1`` of the
  same fit applied to ``t*`` (per fold; ``final`` -> the global ``0.93449``; the ``0.9355`` quoted in iter #28/#29
  notes was a typo, the ``~0.935`` of AMD-METHOD-V-01a is right).
* pixels: the capture's cells (coarse ROI ``AND label != 255``), ``kb`` interior bins whose **centre** has
  ``|g_c - t| <= WIN`` (= 1 calibrated unit), both classes pooled (label-free spread).
* ``sigma(tau) = exp(gamma0 + gamma1 ln tau)``: WLS (weights ``n``) of ``ln sd(Delta | lq)`` on ``ln tau = lq / L_Q``
  over ``lq`` cells with ``n >= N_MIN`` and ``lq > LQ_FLOOR`` (rows strictly above the 1-px tau floor).
* ``sigma_bar`` = pooled sd of ``Delta`` over the same pixels; at application ``ln tau`` is clipped to the fold's
  ``[min, max]`` of the used ``lq`` cells.

Informative only (declared now, no parameter or decision depends on them): held-out zero-mean Gaussian NLL of
``Delta`` under ``sigma(tau)`` vs ``sigma_bar``; per-class ``sd(Delta | lq)`` (key ``c``, audit #28 obs. 3); the
mean of ``Delta`` per ``lq`` (bias); ``sigma_bar`` including floored rows.

Validity (not a selector decision): every ``affine@z2`` fit converged, ``>= MIN_LQ_CELLS`` used ``lq`` cells and
finite parameters in every fit -> ``status = OK``, else ``FIT_FAILED``.

Subcommands: ``run`` (CPU, refuses a dirty tree; Forge stage ``debug``), ``self-test`` (CPU, synthetic, no data).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Final

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "scripts"))

import numpy as np  # noqa: E402

from roadobs.method import g_calib as G  # noqa: E402
from roadobs.method import row_hist as RH  # noqa: E402
from roadobs.method import tau as T  # noqa: E402
from roadobs.method import value_maps as VM  # noqa: E402

STEP: Final[str] = "V-01b-fit"
CAP_DIR: Final[Path] = Path("results/method/v01b/devsynth-sub2-zlow-z2")
OUT_JSON: Final[Path] = Path("results/method/v01b/METHOD-V-01b-fit.json")
WORKER_JSON_SHA256: Final[dict[str, str]] = {
    "worker-00of02.json": "1353e90234022306c985b3f27ea8338efcd692abd8621642f83cee9e29aec781",
    "worker-01of02.json": "fbe45f71632923944daea78c38dfa872b718233fe4a6acba38e1b4d6d549c5d9"}
CAPTURE_CODE_SHA256: Final[str] = "4506ba61742e9cd3e2e1e775ecf0b4421cc91d99a183ad165f7b0ca486c9c80b"
PLAN_SHA256: Final[str] = "940e2d5ee1012892af3d76e6b6f6ef917c1eb35528b555084d87ea6ce5cbfda6"
MANIFEST: Final[Path] = Path("manifests/dev_synth_v1.json")
MANIFEST_SHA256: Final[str] = "303122aa2b560448020a0c6acf555b24912ca65d77f8b663146765ea6d77ccba"
H_G1_JSON: Final[Path] = Path("results/method/g/METHOD-H-g1-fit.json")
H_G1_JSON_SHA256: Final[str] = "743ec426d0c1a72aa6c12f035be67ada4ad221bdaa81020868af5dc1c2f42331"
V_H_FALLBACK: Final[float] = 415.76029962546824   # the single label-free fallback (H-tau1c), audit #28 obs. 2
N_FRAMES: Final[int] = 242
CITIES: Final[tuple[str, ...]] = ("frankfurt", "lindau", "munster")
Z_FINE: Final[float] = 2.0
WIN: Final[float] = 1.0                 # |g_c - t| <= WIN (calibrated units), kb bin centre
N_MIN: Final[int] = 1000                # lq cells used by the sigma(tau) regression
MIN_LQ_CELLS: Final[int] = 5
PAIR_SB_LO: Final[float] = RH.S_LO      # == method_v01b_capture.PAIR_SB_* (asserted against the file meta)
PAIR_SB_STEP: Final[float] = 0.5
PAIR_N_SB: Final[int] = 144
LQ_FLOOR: Final[int] = int(G.quantize_l(np.log(VM.W.Z_LOW * T.HPX_FLOOR / T.PATCH_PX)))   # -425
MOMENTS: Final[tuple[str, ...]] = ("n", "S_l", "S_2", "S_ll", "S_22", "S_l2")
FORGE_STAGE: Final[str] = "debug"


def ws_path(p: Path) -> Path:
    return p if p.is_absolute() else WS / p


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------- calibrations
def affine_params(theta: list[float], zid: int, n_z: int) -> tuple[float, float]:
    """``(e, b)`` of ``g = e * s + b`` for scale ``zid`` of an ``affine_z`` theta ``[a_0..a_{n-1}, b_0..b_{n-1}]``."""
    if len(theta) != 2 * n_z:
        raise ValueError("affine_z theta has the wrong length")
    return float(np.exp(theta[zid])), float(theta[n_z + zid])


def threshold_cal(theta_g1: list[float], t_star: float) -> float:
    e1, b1 = affine_params(theta_g1, 1, 2)
    return e1 * float(t_star) + b1


# --------------------------------------------------------------------------------------------------- affine @ z2
def rowhist_counts(rhs: list[RH.RowHist], city_of: dict[str, int], vh_of: dict[str, float]) -> np.ndarray:
    """``(n_city, 2, N_BAL, N_BINS_ALL)`` pixel counts (city, class, balancing bin of ``ln tau(v; z=2)``, score bin)."""
    out = np.zeros((len(CITIES), 2, G.N_BAL, RH.N_BINS_ALL), np.int64)
    for rh in rhs:
        h = int(rh.hw[0, 0])
        if not (rh.hw[:, 0] == h).all():
            raise ValueError("row-hist frames of different heights")
        vh = np.array([vh_of[i] for i in rh.image_ids], np.float64)
        hpx = np.maximum(T.C_H * (np.arange(h, dtype=np.float64)[None, :] - vh[:, None]), T.HPX_FLOOR)
        bal = G.bal_bin(np.log(Z_FINE * hpx / T.PATCH_PX))
        cid = np.array([city_of[i] for i in rh.image_ids], np.int64)
        for c in RH.CLASSES:
            d = rh.cells[c]
            np.add.at(out, (cid[d["frame"]], c, bal[d["frame"], d["row"]], d["bin"]), d["count"])
    return out


def fit_affine_z2(cnt: np.ndarray, start: tuple[float, float] | None = None) -> G.FitResult:
    """Balanced (pi == 0) logistic ``affine`` fit on summed counts ``(2, N_BAL, N_BINS_ALL)``."""
    cls, bal, b = np.nonzero(cnt)
    count = cnt[cls, bal, b].astype(np.float64)
    w = G.balanced_weights(cls, count, bal, G.N_BAL)
    s = G.bin_score(b)
    z0 = np.zeros(s.shape, np.int64)
    starts = {"z1": np.asarray(start, np.float64)} if start is not None else None
    return G.fit("affine_z", s, np.zeros(s.shape), z0, cls.astype(np.float64), w, 1, starts=starts)


# --------------------------------------------------------------------------------------------------- pairs / sigma
def kb_centre(kb: np.ndarray) -> np.ndarray:
    kb = np.asarray(kb, np.int64)
    c = PAIR_SB_LO + (kb - 0.5) * PAIR_SB_STEP
    return np.where((kb >= 1) & (kb <= PAIR_N_SB), c, np.nan)


def city_cells(P: dict[str, np.ndarray], frame_city: np.ndarray) -> dict[str, np.ndarray]:
    """Sum the per-frame moment cells over frames of the same city: unique ``(city, lq, kb, c)``."""
    city = frame_city[P["frame"]]
    key = np.stack([city, P["lq"].astype(np.int64), P["kb"].astype(np.int64), P["c"].astype(np.int64)], axis=1)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    out = {"city": u[:, 0], "lq": u[:, 1], "kb": u[:, 2], "c": u[:, 3]}
    for m in MOMENTS:
        out[m] = np.bincount(inv, weights=P[m].astype(np.float64), minlength=len(u))
    return out


def delta_sums(C: dict[str, np.ndarray], el: float, bl: float, e2: float, b2: float) -> tuple[np.ndarray, ...]:
    """Per cell ``n, sum Delta, sum Delta^2`` of ``Delta = (e2 s_2 + b2) - (el s_l + bl)`` (exact from moments)."""
    k = b2 - bl
    n = C["n"]
    s1 = e2 * C["S_2"] - el * C["S_l"] + k * n
    s2 = (e2 * e2 * C["S_22"] + el * el * C["S_ll"] - 2 * e2 * el * C["S_l2"]
          + 2 * k * (e2 * C["S_2"] - el * C["S_l"]) + k * k * n)
    return n, s1, s2


def window_mask(C: dict[str, np.ndarray], el: float, bl: float, t: float, floor: bool = False) -> np.ndarray:
    gc = el * kb_centre(C["kb"]) + bl
    m = np.isfinite(gc) & (np.abs(gc - t) <= WIN)
    return m if floor else m & (C["lq"] > LQ_FLOOR)


def per_lq(C: dict[str, np.ndarray], mask: np.ndarray, sums: tuple[np.ndarray, ...]) -> dict[str, np.ndarray]:
    n, s1, s2 = (x[mask] for x in sums)
    uq, inv = np.unique(C["lq"][mask], return_inverse=True)
    N = np.bincount(inv, weights=n, minlength=len(uq))
    M1 = np.bincount(inv, weights=s1, minlength=len(uq)) / np.maximum(N, 1)
    M2 = np.bincount(inv, weights=s2, minlength=len(uq)) / np.maximum(N, 1)
    var = np.maximum(M2 - M1 * M1, 0.0)
    return {"lq": uq, "n": N, "mean": M1, "m2": M2, "sd": np.sqrt(var)}


def fit_sigma(C: dict[str, np.ndarray], el: float, bl: float, e2: float, b2: float, t: float) -> dict[str, Any]:
    sums = delta_sums(C, el, bl, e2, b2)
    st = per_lq(C, window_mask(C, el, bl, t), sums)
    use = (st["n"] >= N_MIN) & (st["sd"] > 0)
    x, yv, w = st["lq"][use] / G.L_Q, np.log(st["sd"][use]), st["n"][use]
    out: dict[str, Any] = {"n_lq_used": int(use.sum()), "n_px_used": float(w.sum())}
    if use.sum() < 2:
        return out | {"gamma0": float("nan"), "gamma1": float("nan"), "sigma_bar": float("nan"),
                      "ln_tau_min": float("nan"), "ln_tau_max": float("nan")}
    X = np.stack([np.ones_like(x), x], axis=1)
    g = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * yv))
    N = w.sum()
    m1 = float((st["mean"][use] * w).sum() / N)
    m2 = float((st["m2"][use] * w).sum() / N)
    resid = yv - X @ g
    return out | {"gamma0": float(g[0]), "gamma1": float(g[1]), "sigma_bar": math.sqrt(max(m2 - m1 * m1, 0.0)),
                  "ln_tau_min": float(x.min()), "ln_tau_max": float(x.max()),
                  "wls_resid_rms": float(math.sqrt((w * resid ** 2).sum() / N))}


def sigma_apply(par: dict[str, Any], tau: np.ndarray) -> np.ndarray:
    """``sigma(tau)`` with ``ln tau`` clipped to the fit's range (AMD-METHOD-V-01b), via ``value_maps.sigma_tau``."""
    lt = np.clip(np.log(np.asarray(tau, np.float64)), par["ln_tau_min"], par["ln_tau_max"])
    return VM.sigma_tau(np.exp(lt), par["gamma0"], par["gamma1"])


def heldout_nll(C: dict[str, np.ndarray], par: dict[str, Any], el: float, bl: float, e2: float, b2: float,
                t: float) -> dict[str, float]:
    """Zero-mean Gaussian NLL per pixel of held-out ``Delta`` (VoI's ``g_2 ~ N(g_c, sigma^2)``), window, no floor."""
    st = per_lq(C, window_mask(C, el, bl, t), delta_sums(C, el, bl, e2, b2))
    N = st["n"].sum()
    if N == 0:
        return {"n_px": 0.0, "nll_sigma_tau": float("nan"), "nll_sigma_bar": float("nan"), "dnll": float("nan")}
    s_tau = sigma_apply(par, np.exp(st["lq"] / G.L_Q))
    s_bar = par["sigma_bar"]

    def nll(s: np.ndarray | float) -> float:
        return float((st["n"] * (np.log(s) + st["m2"] / (2 * np.asarray(s) ** 2))).sum() / N + 0.5 * math.log(2 * math.pi))

    a, b = nll(s_tau), nll(s_bar)
    return {"n_px": float(N), "nll_sigma_tau": a, "nll_sigma_bar": b, "dnll": b - a,
            "sd_heldout": float(math.sqrt(max((st["m2"] * st["n"]).sum() / N - ((st["mean"] * st["n"]).sum() / N) ** 2,
                                              0.0)))}


def lq_table(st: dict[str, np.ndarray]) -> list[dict[str, float]]:
    return [{"lq": int(q), "ln_tau": q / G.L_Q, "n": float(n), "mean": float(m), "sd": float(s)}
            for q, n, m, s in zip(st["lq"], st["n"], st["mean"], st["sd"])]


# --------------------------------------------------------------------------------------------------- analysis
def analyse(C: dict[str, np.ndarray], cnt: np.ndarray, g1: dict[str, Any], t_star: float) -> dict[str, Any]:
    """All fold fits + final fit + informative diagnostics. ``C`` = city cells, ``cnt`` = row-hist counts."""
    folds: dict[str, Any] = {}
    specs = [(c, i) for i, c in enumerate(CITIES)] + [("final", -1)]
    for name, ci in specs:
        th = g1["final"] if ci < 0 else g1["folds"][name]
        el, bl = affine_params(th, 0, 2)
        t = threshold_cal(th, t_star)
        tr = np.ones(len(CITIES), bool)
        if ci >= 0:
            tr[ci] = False
        start = affine_params(th, 1, 2)
        fz2 = fit_affine_z2(cnt[tr].sum(axis=0), start=(math.log(start[0]), start[1]))
        e2, b2 = affine_params(fz2.theta, 0, 1)
        Ctr = {k: v[np.isin(C["city"], np.flatnonzero(tr))] for k, v in C.items()}
        sig = fit_sigma(Ctr, el, bl, e2, b2, t)
        rec: dict[str, Any] = {"g_c": {"e": el, "b": bl, "theta_h_g1": th}, "t": t,
                               "affine_z2": fz2.as_dict() | {"e": e2, "b": b2}, "sigma": sig}
        if ci >= 0 and math.isfinite(sig["gamma0"]):
            Cte = {k: v[C["city"] == ci] for k, v in C.items()}
            rec["heldout"] = heldout_nll(Cte, sig, el, bl, e2, b2, t)
        folds[name] = rec
    fin = folds["final"]
    el, bl, e2, b2, t = fin["g_c"]["e"], fin["g_c"]["b"], fin["affine_z2"]["e"], fin["affine_z2"]["b"], fin["t"]
    sums = delta_sums(C, el, bl, e2, b2)
    info: dict[str, Any] = {"per_lq_pooled": lq_table(per_lq(C, window_mask(C, el, bl, t), sums))}
    for c in (0, 1):
        info[f"per_lq_class{c}"] = lq_table(per_lq(C, window_mask(C, el, bl, t) & (C["c"] == c), sums))
    wf = window_mask(C, el, bl, t, floor=True)
    n, s1, s2 = (x[wf] for x in sums)
    N = n.sum()
    info["sigma_bar_incl_floor"] = float(math.sqrt(max(s2.sum() / N - (s1.sum() / N) ** 2, 0.0))) if N else float("nan")
    info["n_px_window_incl_floor"] = float(N)
    info["n_px_floor_in_window"] = float(N - folds["final"]["sigma"]["n_px_used"])
    ok = all(f["affine_z2"]["converged"] and f["sigma"]["n_lq_used"] >= MIN_LQ_CELLS
             and all(math.isfinite(f["sigma"][k]) for k in ("gamma0", "gamma1", "sigma_bar"))
             for f in folds.values())
    return {"status": "OK" if ok else "FIT_FAILED", "folds": folds, "informative": info}


# --------------------------------------------------------------------------------------------------- inputs
def load_h_g1() -> dict[str, Any]:
    p = ws_path(H_G1_JSON)
    if sha256_file(p) != H_G1_JSON_SHA256:
        raise SystemExit("H-g1 result sha256 != pin")
    d = json.loads(p.read_text())
    if d["decision"]["g_method"] != "affine_z":
        raise SystemExit("H-g1 g_method != affine_z")
    ff = d["primary"]["fold_fits"]
    return {"final": d["final_fit"]["affine_z"]["theta"], "folds": {c: ff[c]["affine_z"]["theta"] for c in CITIES},
            "converged": all(ff[c]["affine_z"]["converged"] for c in CITIES) and d["final_fit"]["affine_z"]["converged"]}


def load_capture() -> tuple[list[dict[str, Any]], dict[str, np.ndarray], list[RH.RowHist], dict[str, Any]]:
    d_dir = ws_path(CAP_DIR)
    workers, parts, rhs = [], [], []
    prov: dict[str, Any] = {}
    for name, pin in WORKER_JSON_SHA256.items():
        p = d_dir / name
        if sha256_file(p) != pin:
            raise SystemExit(f"{name}: sha256 != pin")
        w = json.loads(p.read_text())
        if not (w["all_ok"] and w["worker_git_dirty"] is False and w["code_sha256"] == CAPTURE_CODE_SHA256
                and w["plan_sha256"] == PLAN_SHA256 and w["manifest_sha256"] == MANIFEST_SHA256
                and len(w["frames"]) == len(w["image_ids"]) and all(r["equal"] for r in w["R1"])
                and float(w["v_h_fallback"]) == V_H_FALLBACK):
            raise SystemExit(f"{name}: worker integrity check failed")
        for key in ("pairs", "row_hist_z2"):
            if sha256_file(WS / w[key]["path"]) != w[key]["file_sha256"]:
                raise SystemExit(f"{w[key]['path']}: sha256 != worker JSON")
        with np.load(WS / w["pairs"]["path"], allow_pickle=False) as z:
            P = {k: z[k] for k in z.files}
        meta = json.loads(str(P["meta_json"]))
        if meta["sb_lo_hi_step"] != [PAIR_SB_LO, RH.S_HI, PAIR_SB_STEP] or list(meta["moments"]) != list(MOMENTS) \
                or meta["L_Q"] != G.L_Q or list(P["image_ids"]) != w["image_ids"]:
            raise SystemExit(f"{name}: pairs meta / frame order mismatch")
        rh = RH.load(WS / w["row_hist_z2"]["path"], expect_content_sha256=w["row_hist_z2"]["content_sha256"])
        if rh.image_ids != w["image_ids"]:
            raise SystemExit(f"{name}: row-hist frame order mismatch")
        for i, fr in enumerate(w["frames"]):
            if int(rh.totals[i, 0]) != fr["n_road_px"] or int(rh.totals[i, 1]) != fr["n_obst_px"]:
                raise SystemExit(f"{fr['image_id']}: row-hist totals != worker frame")
        tot = np.bincount(P["frame"], weights=P["n"], minlength=len(w["image_ids"]))
        if not np.array_equal(tot.astype(np.int64), np.array([f["n_sel"] for f in w["frames"]], np.int64)):
            raise SystemExit(f"{name}: pair counts != n_sel")
        workers.append(w)
        parts.append(P)
        rhs.append(rh)
        prov[name] = {"sha256": pin, "worker_git_sha": w["worker_git_sha"], "pairs": w["pairs"]["file_sha256"],
                      "row_hist_z2": w["row_hist_z2"]["file_sha256"], "worker_queue_job": w["worker_queue_job"]}
    frames = [f for w in workers for f in w["frames"]]
    ids = [f["image_id"] for f in frames]
    if len(ids) != N_FRAMES or len(set(ids)) != N_FRAMES:
        raise SystemExit("capture does not hold 242 unique frames")
    off = np.cumsum([0] + [len(w["image_ids"]) for w in workers])
    P = {k: np.concatenate([p[k] + (off[j] if k == "frame" else 0) for j, p in enumerate(parts)])
         for k in ("frame", "lq", "kb", "c", *MOMENTS)}
    return frames, P, rhs, prov


def run_fit(frames: list[dict[str, Any]], P: dict[str, np.ndarray], rhs: list[RH.RowHist], g1: dict[str, Any],
            t_star: float) -> dict[str, Any]:
    cid = {c: i for i, c in enumerate(CITIES)}
    city_of = {f["image_id"]: cid[f["city"]] for f in frames}
    vh_of = {f["image_id"]: float(f["v_h_z1"]) for f in frames}
    frame_city = np.array([cid[f["city"]] for f in frames], np.int64)
    cnt = rowhist_counts(rhs, city_of, vh_of)
    C = city_cells(P, frame_city)
    return analyse(C, cnt, g1, t_star)


# --------------------------------------------------------------------------------------------------- Forge
def forge_metrics(res: dict[str, Any]) -> dict[str, float]:
    m: dict[str, float] = {"status_ok": float(res["status"] == "OK")}
    for name, f in res["folds"].items():
        s = f["sigma"]
        m |= {f"{name}_gamma0": s["gamma0"], f"{name}_gamma1": s["gamma1"], f"{name}_sigma_bar": s["sigma_bar"],
              f"{name}_t": f["t"], f"{name}_e2": f["affine_z2"]["e"], f"{name}_b2": f["affine_z2"]["b"],
              f"{name}_n_lq_used": float(s["n_lq_used"])}
        if "heldout" in f:
            m[f"{name}_heldout_dnll"] = f["heldout"]["dnll"]
    m["sigma_bar_incl_floor"] = res["informative"]["sigma_bar_incl_floor"]
    return m


def forge_upload(out: dict[str, Any], out_path: Path, prov: Any, *, agent: str, mode: str,
                 run_dir: Path | None = None) -> tuple[str | None, str | None]:
    from roadobs.tracking import ForgeRun

    if prov.git_dirty or out["git_dirty"] is not False:
        raise RuntimeError("refusing upload: tree dirty (V-01b-fit decides parameters)")
    if prov.manifest_sha256 != MANIFEST_SHA256:
        raise RuntimeError("manifest sha mismatch")
    metrics = forge_metrics(out["result"])
    cfg = {"step": STEP, "kind": "sigma-fit", "fit_code_sha256": out["script_sha256"], "inputs": out["inputs"],
           "constants": out["constants"], "status": out["result"]["status"]}
    with ForgeRun(stage=FORGE_STAGE, task_id=f"METHOD-{STEP}", agent=agent, split="DEV-synth-v1", prereg_id="METHOD",
                  provenance=prov, config=cfg, mode=mode, run_dir=run_dir,  # type: ignore[arg-type]
                  tags=("method:voi", f"step:{STEP}", f"status:{out['result']['status']}")) as run:
        run.log_artifact_file(out_path, name=f"METHOD-{STEP}", artifact_type="diagnostic")
        run.finalize(n_evaluated=out["n_frames"], n_manifest=N_FRAMES, metrics=metrics, per_image=out["per_frame"],
                     allow_nan_keys=[k for k, v in metrics.items() if isinstance(v, float) and math.isnan(v)])
        return run.run_id, run.url


def cmd_run(args: argparse.Namespace) -> int:
    import g2_d1_oracle_resolution as D1
    from roadobs.tracking import collect_provenance, git_state

    t0 = time.time()
    git_sha, dirty = git_state(WS)
    if dirty:
        raise SystemExit("refusing to run: git tree dirty (audit #29 obs. 2; V-01b-fit decides parameters)")
    if sha256_file(ws_path(MANIFEST)) != MANIFEST_SHA256:
        raise SystemExit("manifest sha256 != pin")
    st = self_test()
    if not st["ok"]:
        raise SystemExit(f"self-test failed: {[k for k, v in st['checks'].items() if not v]}")
    g1 = load_h_g1()
    t_star, t_src = D1.load_t_star()
    frames, P, rhs, prov = load_capture()
    res = run_fit(frames, P, rhs, g1, t_star)
    out = {"what": "METHOD V-01b-fit: affine@z2 + sigma(tau) + sigma_bar, leave-one-city-out (AMD-METHOD-V-01b/-02)",
           "script_sha256": sha256_file(Path(__file__)), "value_maps_sha256": sha256_file(Path(VM.__file__)),
           "g_calib_sha256": sha256_file(Path(G.__file__)), "git_sha": git_sha, "git_dirty": dirty,
           "constants": {"WIN": WIN, "N_MIN": N_MIN, "MIN_LQ_CELLS": MIN_LQ_CELLS, "LQ_FLOOR": LQ_FLOOR, "L_Q": G.L_Q,
                         "Z_FINE": Z_FINE, "V_H_FALLBACK": V_H_FALLBACK, "t_star": t_star},
           "inputs": {"manifest_sha256": MANIFEST_SHA256, "h_g1_json_sha256": H_G1_JSON_SHA256, **t_src,
                      "capture": prov, "plan_sha256": PLAN_SHA256, "capture_code_sha256": CAPTURE_CODE_SHA256},
           "self_test_ok": st["ok"], "n_frames": len(frames), "result": res,
           "per_frame": [{"image_id": f["image_id"], "city": f["city"], "v_h_coarse_ok": f["v_h_coarse_ok"],
                          "n_sel": f["n_sel"]} for f in frames],
           "seconds": round(time.time() - t0, 1)}
    op = ws_path(OUT_JSON)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=1, default=float) + "\n")
    brief = {"status": res["status"], "out": str(OUT_JSON), "sha256": sha256_file(op), "seconds": out["seconds"],
             "folds": {k: {"t": v["t"], "e2": v["affine_z2"]["e"], "b2": v["affine_z2"]["b"],
                           "conv": v["affine_z2"]["converged"], **{x: v["sigma"][x] for x in
                           ("gamma0", "gamma1", "sigma_bar", "n_lq_used", "ln_tau_min", "ln_tau_max")},
                           **({"dnll": v["heldout"]["dnll"]} if "heldout" in v else {})}
                       for k, v in res["folds"].items()}}
    print(json.dumps(brief, indent=1, default=float), flush=True)
    if args.mode == "disabled":
        return 0 if res["status"] == "OK" else 1
    run_id, url = forge_upload(out, op, collect_provenance(manifest_path=ws_path(MANIFEST)), agent=args.agent,
                               mode=args.mode)
    print(f"[{STEP}] Logged to Forge: run_id={run_id} url={url}", flush=True)
    return 0 if res["status"] == "OK" else 1


# --------------------------------------------------------------------------------------------------- self-test
def _cells_from_pixels(frame: np.ndarray, lq: np.ndarray, s_l: np.ndarray, s_2: np.ndarray, cl: np.ndarray
                       ) -> dict[str, np.ndarray]:
    """Same keying / moments as ``method_v01b_capture.frame_pairs`` (per frame cells ``(lq, kb, c)``)."""
    kb = np.clip(np.floor((s_l - PAIR_SB_LO) / PAIR_SB_STEP).astype(np.int64) + 1, 0, PAIR_N_SB + 1)
    key = np.stack([frame, lq, kb, cl], axis=1)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    out = {"frame": u[:, 0], "lq": u[:, 1], "kb": u[:, 2], "c": u[:, 3],
           "n": np.bincount(inv, minlength=len(u)).astype(np.float64)}
    for name, v in (("S_l", s_l), ("S_2", s_2), ("S_ll", s_l * s_l), ("S_22", s_2 * s_2), ("S_l2", s_l * s_2)):
        out[name] = np.bincount(inv, weights=v, minlength=len(u))
    return out


SYN = {"el": 0.589, "bl": 4.275, "e2": 0.62, "b2": 3.8, "t": 0.9345}


def _synth_pairs(rng: np.random.Generator, g0: float, g1: float, n_frames: int = 30, n_px: int = 60_000,
                 sigma_scale: dict[int, float] | None = None) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    """Pixels with ``Delta ~ N(0.1, sigma(tau)^2)``, ``sigma = exp(g0 + g1 ln tau_c)``; 3 cities; ~4 % floored rows
    carrying a huge spread (must be ignored); returns cells, frame -> city, per-pixel arrays for brute force."""
    F = np.repeat(np.arange(n_frames), n_px)
    city = np.arange(n_frames) % 3
    vh = rng.uniform(380, 450, n_frames)
    v = rng.integers(0, 1024, F.size)
    lq = np.stack([G.quantize_l(np.log(VM.tau_coarse(x, 1024))) for x in vh])[F, v]
    tau = np.exp(lq / G.L_Q)
    gc = rng.uniform(SYN["t"] - 2.0, SYN["t"] + 2.0, F.size)
    sig = np.exp(g0 + g1 * np.log(tau))
    sig = np.where(lq <= LQ_FLOOR, 10.0, sig)
    if sigma_scale:
        for c, k in sigma_scale.items():
            sig = np.where(city[F] == c, sig * k, sig)
    d = 0.1 + sig * rng.standard_normal(F.size)
    s_l = (gc - SYN["bl"]) / SYN["el"]
    s_2 = (gc + d - SYN["b2"]) / SYN["e2"]
    cl = (rng.random(F.size) < 0.05).astype(np.int64)
    P = _cells_from_pixels(F, lq, s_l, s_2, cl)
    return P, city, {"F": F, "lq": lq, "s_l": s_l, "d": d, "cl": cl}


def _synth_rowhist(rng: np.random.Generator, td: Path, a: float, b: float) -> tuple[list[RH.RowHist], dict, dict]:
    """Small frames whose exact class log LR is ``e^a s + b`` (g_calib.synth_scores with alpha1 = beta1 = beta2 = 0)."""
    acc = RH.RowHistAccumulator()
    city_of, vh_of = {}, {}
    for f in range(24):
        h, w = 96, 128
        y = (rng.random((h, w)) < (0.02 + 0.3 * (np.arange(h)[:, None] / h))).astype(np.int64)   # row-varying prior
        s = G.synth_scores(rng, np.zeros((h, w)), y, (a, 0.0, b, 0.0, 0.0))
        lbl = y.astype(np.uint8)
        lbl[:5] = 255
        iid = f"f{f:02d}"
        acc.add(iid, f"seq{f % 6}", s.astype(np.float32), lbl)
        city_of[iid], vh_of[iid] = f % 3, 20.0
    acc.save(td / "rh.npz", {"x": 1})
    return [RH.load(td / "rh.npz")], city_of, vh_of


def self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    rng = np.random.default_rng(0)
    el, bl, e2, b2, t = SYN["el"], SYN["bl"], SYN["e2"], SYN["b2"], SYN["t"]
    # constants
    checks["lq_floor_pin"] = LQ_FLOOR == -425 and PAIR_N_SB == int(round((RH.S_HI - PAIR_SB_LO) / PAIR_SB_STEP))
    checks["kb_centre"] = (kb_centre(np.array([1, PAIR_N_SB]))[0] == PAIR_SB_LO + 0.25
                           and np.isnan(kb_centre(np.array([0, PAIR_N_SB + 1]))).all())
    # (1) moments -> exact per-lq sd of Delta over the window pixels (brute force on pixels)
    G0, G1 = -0.2, -0.35
    P, city, px = _synth_pairs(rng, G0, G1)
    C = city_cells(P, city)
    st = per_lq(C, window_mask(C, el, bl, t), delta_sums(C, el, bl, e2, b2))
    kbp = np.clip(np.floor((px["s_l"] - PAIR_SB_LO) / PAIR_SB_STEP).astype(np.int64) + 1, 0, PAIR_N_SB + 1)
    sel = (np.abs(el * kb_centre(kbp) + bl - t) <= WIN) & (px["lq"] > LQ_FLOOR)
    d_px = (e2 * ((px["s_l"] * el + bl + px["d"] - b2) / e2) + b2) - (el * px["s_l"] + bl)   # == px["d"]
    errs = []
    for q in st["lq"][:: max(1, len(st["lq"]) // 12)]:
        dq = d_px[sel & (px["lq"] == q)]
        i = int(np.flatnonzero(st["lq"] == q)[0])
        errs.append(max(abs(st["sd"][i] - dq.std()) / dq.std(), abs(st["mean"][i] - dq.mean()), abs(st["n"][i] - dq.size)))
    info["moment_max_err"] = float(max(errs))
    checks["moments_exact_sd"] = max(errs) < 1e-7 and len(errs) >= 8
    # (2) recovery of gamma; floored rows (sigma 10) ignored; sigma_bar = pooled brute-force sd of the used pixels
    fs = fit_sigma(C, el, bl, e2, b2, t)
    info["recovered"] = {k: fs[k] for k in ("gamma0", "gamma1", "sigma_bar", "n_lq_used", "ln_tau_min", "ln_tau_max")}
    checks["gamma_recovered"] = abs(fs["gamma0"] - G0) < 0.03 and abs(fs["gamma1"] - G1) < 0.03
    used_q = st["lq"][(st["n"] >= N_MIN) & (st["sd"] > 0)]
    dpool = d_px[sel & np.isin(px["lq"], used_q)]
    checks["sigma_bar_brute"] = abs(fs["sigma_bar"] - dpool.std()) < 1e-7 and fs["n_px_used"] == dpool.size
    checks["floor_excluded"] = bool(st["lq"].min() > LQ_FLOOR) and fs["ln_tau_min"] > LQ_FLOOR / G.L_Q
    # (3) negative control: gamma1 = 0 -> fitted gamma1 ~ 0 and sigma(tau) ~ sigma_bar (voi -> w * unc)
    Pn, cityn, _ = _synth_pairs(np.random.default_rng(1), -0.2, 0.0)
    fn = fit_sigma(city_cells(Pn, cityn), el, bl, e2, b2, t)
    info["null_gamma1"] = fn["gamma1"]
    checks["null_gamma1_zero"] = abs(fn["gamma1"]) < 0.02 and abs(math.exp(fn["gamma0"]) / fn["sigma_bar"] - 1) < 0.02
    # (4) the window is applied (pixels outside |g_c - t| <= 1 change nothing); N_MIN filter applied
    Cw = {k: v.copy() for k, v in C.items()}
    out_w = ~window_mask(C, el, bl, t, floor=True)
    Cw["S_22"] = np.where(out_w, Cw["S_22"] * 50.0, Cw["S_22"])
    checks["window_applied"] = fit_sigma(Cw, el, bl, e2, b2, t)["gamma1"] == fs["gamma1"]
    small_q = st["lq"][st["n"] < N_MIN]
    Cs = {k: v.copy() for k, v in C.items()}
    m_s = np.isin(Cs["lq"], small_q)
    Cs["S_22"] = np.where(m_s, Cs["S_22"] * 50.0, Cs["S_22"])
    checks["n_min_applied"] = bool(small_q.size > 0) and fit_sigma(Cs, el, bl, e2, b2, t)["gamma1"] == fs["gamma1"]
    # (5) clip at application
    lo, hi = fs["ln_tau_min"], fs["ln_tau_max"]
    sv = sigma_apply(fs, np.exp(np.array([lo - 2, lo, hi, hi + 2])))
    checks["clip_applied"] = sv[0] == sv[1] and sv[2] == sv[3] and abs(sv[1] - math.exp(fs["gamma0"] + fs["gamma1"] * lo)) < 1e-12
    # (6) affine@z2 recovery under a row-varying prior; balanced fit beats nothing else in; start does not matter
    with tempfile.TemporaryDirectory() as td:
        rhs, city_of, vh_of = _synth_rowhist(np.random.default_rng(2), Path(td), -0.45, 3.9)
        cnt = rowhist_counts(rhs, city_of, vh_of)
        fa = fit_affine_z2(cnt.sum(axis=0))
        fb = fit_affine_z2(cnt.sum(axis=0), start=(-0.4, 3.9))
        info["affine_z2_recovered"] = fa.theta
        checks["affine_z2_recovered"] = fa.converged and abs(fa.theta[0] + 0.45) < 0.06 and abs(fa.theta[1] - 3.9) < 0.15
        checks["affine_z2_start_invariant"] = abs(fa.loss - fb.loss) < 1e-9
        checks["rowhist_counts_total"] = int(cnt.sum()) == int(sum(rh.totals.sum() for rh in rhs))
        # (7) full analysis on synthetic inputs: fold isolation (lindau x3 spread -> only its own fold unchanged)
        g1 = {"final": [math.log(el), -0.4068, bl, 3.9357], "folds": {c: [math.log(el), -0.4068, bl, 3.9357] for c in CITIES}}
        r0 = analyse(C, cnt, g1, -4.508)
        P3, city3, _ = _synth_pairs(np.random.default_rng(0), G0, G1, sigma_scale={1: 3.0})
        r3 = analyse(city_cells(P3, city3), cnt, g1, -4.508)
        same = r3["folds"]["lindau"]["sigma"]["gamma0"] == r0["folds"]["lindau"]["sigma"]["gamma0"]
        diff = all(r3["folds"][c]["sigma"]["gamma0"] != r0["folds"][c]["sigma"]["gamma0"] for c in ("frankfurt", "munster", "final"))
        checks["fold_isolation"] = bool(same and diff)
        checks["heldout_sees_city"] = r3["folds"]["lindau"]["heldout"]["sd_heldout"] > 2 * r0["folds"]["lindau"]["heldout"]["sd_heldout"]
        checks["status_ok_synth"] = r0["status"] == "OK" and r0["folds"]["final"]["affine_z2"]["converged"]
        checks["heldout_tau_helps_when_true"] = all(r0["folds"][c]["heldout"]["dnll"] > 0 for c in CITIES)
        checks["deterministic"] = json.dumps(analyse(C, cnt, g1, -4.508), default=float) == json.dumps(r0, default=float)
        # (8) threshold rule: per fold t = e^{a_z1} t* + b_z1; the real final H-g1 fit gives the global 0.93449
        checks["t_rule"] = abs(threshold_cal(g1["final"], -4.508) - (math.exp(-0.4068) * -4.508 + 3.9357)) < 1e-12
        hp = ws_path(H_G1_JSON)
        if hp.exists() and sha256_file(hp) == H_G1_JSON_SHA256:
            tg = threshold_cal(load_h_g1()["final"], -4.508)
            info["t_global_h_g1"] = tg
            checks["t_global_0p9345"] = abs(tg - 0.93449) < 1e-4
        # (9) full upload path on a real ForgeRun (wandb disabled) + clean-tree guard
        from roadobs.tracking import ForgeRun as _FR  # noqa: F401  (import check)
        from roadobs.tracking import Provenance

        prov = Provenance(git_sha="0" * 40, git_dirty=False, ckpt_sha256="c" * 64, manifest_sha256=MANIFEST_SHA256,
                          eval_sha="e" * 64, hashes_verified=True)
        op = Path(td) / "fit.json"
        fake = {"git_dirty": False, "script_sha256": "s" * 64, "inputs": {"x": 1}, "constants": {"WIN": WIN},
                "result": r0, "n_frames": N_FRAMES,
                "per_frame": [{"image_id": f"f{i}", "city": "x", "v_h_coarse_ok": True, "n_sel": 1} for i in range(N_FRAMES)]}
        op.write_text(json.dumps(fake, default=float))

        def _up(dd: dict[str, Any], pv: Any) -> str:
            try:
                forge_upload(dd, op, pv, agent="claude", mode="disabled", run_dir=Path(td) / "wb")
                return "ok"
            except RuntimeError:
                return "guard"
            except Exception as e:  # noqa: BLE001
                return f"error:{type(e).__name__}:{e}"

        r_ok = _up(fake, prov)
        info["forge_upload"] = r_ok
        checks["forge_upload_end_to_end"] = r_ok == "ok"
        checks["forge_guard_dirty"] = (_up(fake | {"git_dirty": True}, prov) == "guard"
                                       and _up(fake, Provenance(**{**prov.as_config(), "git_dirty": True,
                                                                   "hash_problems": ()})) == "guard")
    checks = {k: bool(v) for k, v in checks.items()}
    return {"ok": all(checks.values()), "n_pass": sum(checks.values()), "n_checks": len(checks), "checks": checks,
            "info": info}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--agent", default="claude")
    p.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    sub.add_parser("self-test")
    args = ap.parse_args()
    if args.cmd == "self-test":
        r = self_test()
        print(json.dumps(r, indent=1, default=float))
        return 0 if r["ok"] else 1
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
