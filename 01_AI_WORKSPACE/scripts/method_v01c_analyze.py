#!/usr/bin/env python3
"""METHOD H-v1 analysis (AMD-METHOD-V-01c-3, ``coord/DECISIONS.md``): the four claims C1-C4 of the VoI selector
arms against UEM D-D at ``B = N_DD``. CPU only.

Committed BEFORE any arm record of ``scripts/method_v01c_arms.py`` is read or aggregated (R3); the rule itself was
committed first (``588d1e5``). Reuses the vectorised official statistics of ``scripts/method_g2_analyze.py``
(imported, not modified: its sha stays pinned by the H-g2 result).

Subcommands
-----------
``run --split dev-synth``  informative: the 4 sha-pinned DEV-synth arm shards + the sha-pinned H-g2 ``raw`` records
                           at ``t*`` as the baseline (``cap`` 11621).
``run --split dev-real``   decisive: refuses until the DEV-real arm shards are pinned (pin-only commit after the
                           run; the DEV-real driver sha is pinned before the GPU job, audit #38 obs. 1); baseline = the sha-pinned D1 ``z1-roi`` records at ``t*``
                           (index 65, D0 parity 229/229, ``cap`` 1496). ``--latency`` = the sha-pinned ABAB JSON of
                           V-01c-2b-3, format-validated (else ``PENDING_LATENCY``). Refuses ``--mode`` other than
                           ``online`` and a dirty / unknown git tree (audit #35 obs. 1), before any input is read.
``self-test``              synthetic frames through the real ``make_record``; reads no arm record.

Grid per split (AMD-METHOD-V-01c-3a / -3b): ``dev-synth`` = ``g_maps.cal_grid()`` (49, the pinned shards);
``dev-real`` = ``grid_v01c.arm_grid()`` (101, prefix = ``cal_grid()``). On a longer grid every arm also reports the
``t_eq`` it would have on the 49-point prefix, ``fp_sum_minus_cap``, the FP excess one grid point below ``t_eq`` and the
grid step there (audit #37 obs. 2; informative, the verdict uses the split grid).

Rule (AMD-METHOD-V-01c-3)
-------------------------
* Operating point per arm: ``t_eq`` = smallest ``cal_grid`` threshold whose suffix keeps ``fp_sum <= cap``
  (``cap`` = baseline FP at ``t*`` on the same split); lower edge / infeasible => ``GRID_EDGE`` (no verdict for the
  claims containing the arm).
* Statistics: ``f1_mean``; ``recall_small`` (official hit fraction, 50 <= area < 1024 px pooled); guards on
  ``recall_large`` (area >= 1024 px), pixel ``AP``, ``fp_per_frame``. Paired sequence-block bootstrap (2000, seed 0),
  thresholds fixed on the full run; one-sided p.
* ``delta = 0.01``. Superiority: ``d >= delta`` AND ``p_holm < 0.025`` (``p = P*(d* <= 0)``) AND CI95 low > 0.
  Non-inferiority (C2): ``p_holm < 0.025`` (``p = P*(d* <= -delta)``) AND CI95 low > ``-delta``. Holm per claim.
* Guards on a passing pair (point estimates): ``dAP >= -0.01``, ``dfp_per_frame <= +0.1``, ``drecall_large >= -0.02``.
* Claim: ``GRID_EDGE`` if one of its arms is at the edge; ``PASS`` iff some (eligible) pair passes a test with its
  guards ok; else ``FAIL``. C1 / C2 then need the ABAB latency (C1 ``p50`` ratio <= 1.05, C2 ``p95`` ratio <= 0.75),
  else ``PASS_FWD_ONLY``; no ABAB => ``PENDING_LATENCY``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

import numpy as np  # noqa: E402

import method_g2_analyze as G2A  # noqa: E402
from roadobs import d1_analysis as DA  # noqa: E402

HYP: Final[str] = "H-v1"
STEP: Final[str] = "V-01c-3"
RULE_COMMIT: Final[str] = "588d1e5"
N_DD: Final[int] = 45
DELTA: Final[float] = 0.01                 # min effect (superiority) and NI margin = Plan A-lite "loss <= 1 pp"
DELTA_LARGE: Final[float] = 0.02           # guard: recall on components >= 1024 px
AP_MARGIN: Final[float] = 0.01             # guard: pixel AP (PREREG non-inferiority)
FP_MARGIN: Final[float] = 0.1              # guard: FP / frame (PREREG non-inferiority)
ALPHA: Final[float] = 0.025                # one-sided
LAT_C1_P50: Final[float] = 1.05
LAT_C2_P95: Final[float] = 0.75
EFF_COST_MAX: Final[float] = 0.5 * N_DD    # C2 eligibility: mean cost <= 22.5 forwards
T_COMMON: Final[float] = 0.875             # grid point nearest to t = 0.93449 (secondary, informative)
STATS: Final[tuple[str, ...]] = ("f1_mean", "recall_small")
LARGE_BINS: Final[tuple[str, ...]] = ("1024_4096", "4096_inf")
BASE: Final[str] = "base"
ARMS: Final[tuple[str, ...]] = ("uniform_K41", "sahi", "uniform_K18", "const_K41", "band", "unc_K41", "voi_K41",
                                "const_K18", "unc_K18", "voi_K18", "oracle_K41")   # == arms.ARM_ORDER (self-test)
CLAIMS: Final[dict[str, dict[str, Any]]] = {
    "C1_eq_budget": {"kind": "sup", "pairs": (("voi_K41", BASE),), "stats": STATS, "latency": ("p50", LAT_C1_P50)},
    "C2_efficiency": {"kind": "ni", "pairs": (("voi_K18", BASE), ("band", BASE)), "stats": ("f1_mean",),
                      "latency": ("p95", LAT_C2_P95)},
    "C3_mechanism": {"kind": "sup", "pairs": (("voi_K41", "unc_K41"), ("voi_K41", "const_K41"),
                                              ("voi_K18", "unc_K18"), ("voi_K18", "const_K18")),
                     "stats": STATS, "latency": None},
    "C4_vs_uniform": {"kind": "sup", "pairs": (("voi_K41", "uniform_K41"), ("voi_K18", "uniform_K18")),
                      "stats": STATS, "latency": None},
}
ELIGIBLE_COST_CLAIMS: Final[tuple[str, ...]] = ("C2_efficiency",)
DRIVER: Final[str] = "scripts/method_v01c_arms.py"
CORE_SHA256: Final[dict[str, str]] = {           # the arms themselves: identical on both splits
    "src/roadobs/method/arms.py": "b1c3187aa1d1e99fbf9ba4c9a9579db305494cee99c32836af310c81279b82ed",
    "src/roadobs/method/fusion.py": "0ea1874c89651e2121af1fdc1c04cd9bc8ca6f540e849033b58a6af610b597e1",
    "src/roadobs/method/value_maps.py": "e94297d054529fda9712ccb63f042168deba88cad0fba4de1707943af31910db"}
GRID_V01C_SHA256: Final[str] = "9f85a5246c294e80ed11217304a83b935392251349987608f9ade11b0fc8c153"
PRODUCER_SHA256: Final[dict[str, str]] = {DRIVER: "2b7cf6f86c7230d4c5291ee45d99fd15b6243ca697a6d084e1110aec2492ef1b",
                                          **CORE_SHA256}                                    # DEV-synth shards
DEVSYNTH_DRIVER_COMMIT: Final[str] = "913b176"   # worker commit of shard 0 (the driver file is the same on eacddfc)
N_PREFIX: Final[int] = 49                        # len(g_maps.cal_grid()) = prefix of grid_v01c.arm_grid()
SPLITS: Final[dict[str, dict[str, Any]]] = {
    "dev-synth": {
        "role": "informative", "manifest": "manifests/dev_synth_v1.json",
        "manifest_sha256": "303122aa2b560448020a0c6acf555b24912ca65d77f8b663146765ea6d77ccba",
        "arms_dir": "results/method/v01c/devsynth-arms",
        "arms_shards": {0: "253708ee612b94a045d2c4ac50edb309193cef5643452871cc73e9a711e3c7e0",
                        1: "150dd0fd98a92eb59d7afa96054959da1be3d9b2998f2cac6d2cb97b5fbe813f",
                        2: "fe9ad722e505cda00553b07925288734e8cba05833d43032726e80773e847148",
                        3: "6d17fa0b820aa70052b4ea4d7eb10783a73e26a43074c336789d4ca367137d6f"},
        "grid": "cal_grid", "producer_sha256": PRODUCER_SHA256, "r1_keys": ("a", "b", "c", "d"),
        "latency_sha256": None,                 # ABAB runs on DEV-real frames only
        "base": "hg2-raw", "n_frames": 484, "n_seq": 219, "n_small": 724, "cap": 11621},
    "dev-real": {
        "role": "decisive", "manifest": "manifests/laf_train_g2_stride5_229.json",
        "manifest_sha256": "09fddecb4638dc6f1234653a40947037ba8cc424e13e5a9c8a2c85b84012b905",
        "arms_dir": "results/method/v01c/devreal-arms",
        "arms_shards": {0: "2c8200e5029d1b6d20b4e0d9b55f74c7a761ffea8f3fb1dfbc0072692d721d3e",
                        1: "4952b4d7d1486972c0c9eed373051c98a14e28ed0bf8bb32afdd6f9e5d927d43",
                        2: "6078429ae09caed61abdb9c6528428a29944083c06ded944f3b721759fdd4906",
                        3: "dc9f1a146aeaf9c9da21cbe6f3d31a3baa6d82d3298f454b7449abbaace9915d"},
        # ^ pin-only commit after the DEV-real run (AMD-METHOD-V-01c-3, audit #39 obs. 1-2): = worker JSONs = Forge
        #   j9jfflq1 / 0siv977i / x8nrhi7g / uhbpz33y; jobs P1-20261217T122855Z-...-shard{0..3} (4 done / 0 failed)
        "grid": "arm_grid",                     # AMD-METHOD-V-01c-3a
        "producer_sha256": {**CORE_SHA256, "src/roadobs/method/grid_v01c.py": GRID_V01C_SHA256,
                            DRIVER: "e71d17c489d8c1149bfbb36a3c0c9d8e6558e0d2ee53df96f3b1843e2ad653e7"},
        # ^ DEV-real driver (R1 e) = d51bfd9:scripts/method_v01c_arms.py, pinned BEFORE the GPU job (audit #38 obs. 1)
        "r1_keys": ("a", "b", "c", "d", "e"),
        "latency_sha256": "e2d728f0a142db092eb3af3671bde1b04b6b7716fd3f778987831db3afd04bf8",
        # ^ ABAB JSON of V-01c-2b-3, pin-only commit after the job: P1-20261217T204408Z-...-abab-devreal, Forge 7ppgqfpv
        "base": "d1-z1-roi", "base_path": "results/g2/d1/z1-roi/shard-00of01.json.gz",
        "base_sha256": "206b13348aa68c989d63f51eb1bae94612bf81142bbfab69b65d9aaf32e02122", "base_t_index": 65,
        "n_frames": 229, "n_seq": 51, "n_small": 196, "cap": 1496},
}
# ABAB latency JSON of V-01c-2b-3 (AMD-METHOD-V-01c-3 §Latency; format fixed by AMD-METHOD-V-01c-3b, audit #35 obs. 2)
LAT_STEP: Final[str] = "V-01c-2b-3"
DEVREAL_LATENCY_PATH: Final[str] = "results/method/v01c/abab/METHOD-V-01c-2b-3-abab-devreal.json"   # self-test only
LAT_ARMS_REQUIRED: Final[tuple[str, ...]] = ("voi_K41", "voi_K18", "band")
LAT_ARMS_ALLOWED: Final[tuple[str, ...]] = (*LAT_ARMS_REQUIRED, "uniform_K41")
LAT_PROTOCOL: Final[dict[str, Any]] = {
    "order": "ABAB", "n_warmup": 30, "n_frames": 200, "n_repeats": 1, "cuda_synchronize": True,
    "torch_num_threads": 8, "env_threads": {"OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8"},
    "baseline": "uem_dd_official_z1", "candidate": "arm_deployed_alone", "deploy_cpu_included": True}
LAT_REL_TOL: Final[float] = 1e-9
SHARD_SAME_KEYS: Final[tuple[str, ...]] = ("step", "tag", "plan_sha256", "manifest_sha256", "num_shards", "arms",
                                           "deployable", "cal_thresholds", "acc_budget_bytes", "params",
                                           "fit_json_sha256", "code_sha256", "t_star")
OUT_DIR: Final[Path] = Path("results/method/v01c")


def _sw() -> Any:
    return G2A._sw()


def sha256_file(p: Path) -> str:
    from roadobs.frame_records import sha256_file as s

    return s(p)


def split_grid(cfg: Mapping[str, Any]) -> list[float]:
    from roadobs.method import g_maps as GM
    from roadobs.method import grid_v01c as GV

    if cfg["grid"] == "cal_grid":
        return list(GM.cal_grid())
    if cfg["grid"] == "arm_grid":
        return GV.arm_grid()
    raise ValueError(cfg["grid"])


def teq_diag(fp_tot: np.ndarray, cap: int, grid: Sequence[float], i: int | None, n_prefix: int | None
             ) -> dict[str, Any]:
    """Informative (audit #37 obs. 2): ``t_eq`` on the 49-point prefix vs the full grid, the FP excess one grid point
    below ``t_eq`` and the grid step there (a coarse step can leave an arm far under ``cap``: conservative)."""
    out: dict[str, Any] = {}
    if i is not None and i > 0:
        out["fp_prev_minus_cap"] = int(fp_tot[i - 1]) - int(cap)
        out["grid_step_at_t_eq"] = float(grid[i]) - float(grid[i - 1])
    if n_prefix is not None and len(grid) > n_prefix:
        ip, sp = G2A.operating_point(fp_tot[:n_prefix], cap)
        out |= {"t_index_prefix49": ip, "status_prefix49": sp, "t_eq_prefix49": None if ip is None else grid[ip],
                "t_eq_moved_by_extension": ip != i}
    return out


# --------------------------------------------------------------------------------------------------- statistics
def build_comps(base_recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    sw = _sw()
    sizes, cframe = G2A.comp_table(base_recs)
    bins = np.asarray([sw.area_bin(float(a)) for a in sizes]) if len(sizes) else np.asarray([], dtype=str)
    return {"frame": cframe, "sizes": sizes, "bins": bins, "bin_names": [b for b, _, _ in sw.AREA_BINS],
            "small": np.isin(bins, DA.SMALL_BINS), "large": np.isin(bins, LARGE_BINS)}


def stats_at(tab: Mapping[str, np.ndarray], i: int, comps: Mapping[str, Any], n_f: int) -> dict[str, Any]:
    out = G2A.point_stats(tab, i, comps, n_f)
    onec = np.ones((1, n_f))[:, comps["frame"]]
    out["recall_large"] = (float(G2A.recall_w(onec, comps["large"], tab["hit_frac"][:, i])[0])
                           if comps["large"].any() else math.nan)
    tp, fn, fp = (int(tab[k][:, i, -1].sum()) for k in ("tp", "fn", "fp"))
    out["f1_75"] = 2 * tp / (2 * tp + fn + fp) if (2 * tp + fn + fp) else math.nan
    return out


def official_check_ext(recs: Sequence[Mapping[str, Any]], i: int, ps: Mapping[str, Any]) -> float:
    """``G2A.official_check`` (f1_mean, fp/frame, pooled small recall) + pooled large recall + F1 at sIoU 0.75."""
    from roadobs.frame_records import segment_metrics_at

    d = G2A.official_check(recs, i, ps)
    o = segment_metrics_at(recs, i)
    sw = _sw()
    n = [o[f"n_comp_bin_{b}"] for b in LARGE_BINS]
    r_large = (sum(o[f"recall_bin_{b}"] * k for b, k in zip(LARGE_BINS, n) if k) / sum(n)) if sum(n) else math.nan
    f1_75 = o[f"f1_{sw._siou_key(float(sw.THRESH_SIOU[-1]))}"]
    for a, b in ((r_large, ps["recall_large"]), (f1_75, ps["f1_75"])):
        if math.isnan(a) and math.isnan(b):
            continue
        d = max(d, abs(a - b)) if not (math.isnan(a) or math.isnan(b)) else math.inf
    return d


def pair_test(rep_a: np.ndarray, rep_c: np.ndarray, delta: float, kind: str) -> dict[str, Any]:
    """Bootstrap CI95 + one-sided p of ``a - c``: sup p = P*(d* <= 0), NI p = P*(d* <= -DELTA)."""
    d = rep_a - rep_c
    v = d[np.isfinite(d)]
    if v.size == 0 or not math.isfinite(delta):
        return {"delta": delta, "ci95_lo": math.nan, "ci95_hi": math.nan, "p_one_sided": 1.0, "n_valid": int(v.size)}
    lo, hi = np.quantile(v, [ALPHA, 1.0 - ALPHA])
    p = float(np.mean(v <= 0.0)) if kind == "sup" else float(np.mean(v <= -DELTA))
    return {"delta": float(delta), "ci95_lo": float(lo), "ci95_hi": float(hi), "p_one_sided": p, "n_valid": int(v.size)}


def test_passes(kind: str, t: Mapping[str, Any]) -> bool:
    if kind == "sup":
        return bool(t["delta"] >= DELTA and t["p_holm"] < ALPHA and t["ci95_lo"] > 0)
    if kind == "ni":
        return bool(t["p_holm"] < ALPHA and t["ci95_lo"] > -DELTA)
    raise ValueError(kind)


def guards(pa: Mapping[str, Any], pc: Mapping[str, Any]) -> dict[str, Any]:
    d_ap = pa["AP"] - pc["AP"]
    d_fp = pa["fp_per_frame"] - pc["fp_per_frame"]
    both_nan = math.isnan(pa["recall_large"]) and math.isnan(pc["recall_large"])
    d_large = math.nan if both_nan else pa["recall_large"] - pc["recall_large"]
    g = {"d_AP": d_ap, "d_fp_per_frame": d_fp, "d_recall_large": d_large,
         "ap_ok": bool(d_ap >= -AP_MARGIN), "fp_ok": bool(d_fp <= FP_MARGIN),
         "large_ok": bool(both_nan or d_large >= -DELTA_LARGE)}       # no large component on the split => n/a
    g["ok"] = g["ap_ok"] and g["fp_ok"] and g["large_ok"]
    return g


def decide_claim(spec: Mapping[str, Any], status: Mapping[str, str], tests: Mapping[str, Mapping[str, Any]],
                 grd: Mapping[str, Mapping[str, Any]], eligible: Mapping[str, bool]) -> dict[str, Any]:
    arms_in = sorted({x for p in spec["pairs"] for x in p if x != BASE})
    edge = [a for a in arms_in if status.get(a) != "OK"]
    if edge:
        return {"verdict": "GRID_EDGE", "blocked_arms": edge, "passing_pairs": []}
    passing = []
    for a, c in spec["pairs"]:
        key = f"{a}|{c}"
        ok_stats = [s for s in spec["stats"] if tests[f"{key}|{s}"]["pass"]]
        if ok_stats and grd[key]["ok"] and eligible.get(a, True):
            passing.append({"pair": key, "arm": a, "stats": ok_stats})
    return {"verdict": "PASS" if passing else "FAIL", "blocked_arms": [], "passing_pairs": passing}


def apply_latency(spec: Mapping[str, Any], dec: Mapping[str, Any], lat: Mapping[str, Any] | None) -> dict[str, Any]:
    """C1 / C2: a quality PASS also needs the ABAB ratio (``lat[arm]['ratio_p50' | 'ratio_p95']``)."""
    out = dict(dec)
    if spec["latency"] is None or dec["verdict"] != "PASS":
        out["final"] = dec["verdict"]
        return out
    key, lim = spec["latency"]
    arms = [p["arm"] for p in dec["passing_pairs"]]
    got = {a: (lat or {}).get(a, {}).get(f"ratio_{key}") for a in arms}
    ok = [a for a, r in got.items() if r is not None and math.isfinite(r) and r <= lim]
    out["latency"] = {"stat": key, "limit": lim, "ratios": got, "arms_ok": ok}
    if ok:
        out["final"] = "PASS"
    elif any(r is None for r in got.values()):
        out["final"] = "PENDING_LATENCY"
    else:
        out["final"] = "PASS_FWD_ONLY"
    return out


def selection_summary(frames: Sequence[Mapping[str, Any]], arms: Sequence[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for a in arms:
        s = [f["selection"]["arms"][a] for f in frames]
        cost = np.asarray([x["cost"] for x in s], dtype=np.float64)

        def _mean(k: str, rows: list[Mapping[str, Any]] = s) -> float:
            v = [x[k] for x in rows if x.get(k) is not None]
            return float(np.mean(v)) if v else math.nan

        out[a] = {"cost_mean": float(cost.mean()), "cost_max": float(cost.max()), "cost_le_N_DD": bool(cost.max() <= N_DD),
                  "overlap_mean_roi": _mean("overlap_mean_roi"), "fine_frac_roi": _mean("fine_frac_roi"),
                  "deploy_cpu_p50_ms": float(np.median([x["deploy_cpu_ms"] for x in s]))}
    return out


def analyze_core(base_recs: Sequence[Mapping[str, Any]], base_t: int, arm_recs: Mapping[str, Sequence[Mapping[str, Any]]],
                 grid: Sequence[float], seq_ids: Sequence[str], sel: Mapping[str, Mapping[str, Any]], *,
                 lat: Mapping[str, Any] | None = None, n_boot: int = DA.N_BOOT, seed: int = DA.SEED,
                 check_official: bool = True, claims: Mapping[str, Mapping[str, Any]] = CLAIMS,
                 n_prefix: int | None = None) -> dict[str, Any]:
    from roadobs.frame_records import pixel_metrics
    from roadobs.method import g_maps as GM

    grid = [float(g) for g in grid]
    if any(b <= a for a, b in zip(grid, grid[1:])):
        raise ValueError("grid must be strictly increasing")
    if n_prefix is not None and grid[:n_prefix] != list(GM.cal_grid()):
        raise ValueError("the t_eq prefix diagnostic needs a grid whose prefix is cal_grid()")
    for a, recs in arm_recs.items():
        if any(len(r["seg"]) != len(grid) for r in recs):
            raise AssertionError(f"arm {a}: records are not on the analysis grid ({len(grid)} thresholds)")
    n_f, n_thr = len(base_recs), len(grid)
    ids = [r["image_id"] for r in base_recs]
    if [r["seq_id"] for r in base_recs] != list(seq_ids):
        raise AssertionError("baseline seq ids differ from the manifest")
    comps = build_comps(base_recs)
    for a, recs in arm_recs.items():
        s2, f2 = G2A.comp_table(recs)
        if [r["image_id"] for r in recs] != ids or not (np.array_equal(s2, comps["sizes"]) and
                                                         np.array_equal(f2, comps["frame"])):
            raise AssertionError(f"arm {a}: frames / GT components differ from the baseline")
    base_tab = G2A.arm_table(base_recs, len(base_recs[0]["seg"]))
    cap = int(base_tab["fp_frame"][:, base_t].sum())
    tabs = {a: G2A.arm_table(recs, n_thr) for a, recs in arm_recs.items()}
    i_common = grid.index(T_COMMON)
    pts: dict[str, dict[str, Any]] = {
        BASE: {"status": "OK", "t_index": base_t, **stats_at(base_tab, base_t, comps, n_f),
               "AP": pixel_metrics(base_recs)["AP"]}}
    common: dict[str, dict[str, Any]] = {}
    max_dev = official_check_ext(base_recs, base_t, pts[BASE]) if check_official else 0.0
    for a, recs in arm_recs.items():
        fp_tot = tabs[a]["fp_frame"].sum(axis=0)
        i, st = G2A.operating_point(fp_tot, cap)
        e: dict[str, Any] = {"status": st, "t_index": i, "t_eq": None if i is None else grid[i],
                             "AP": pixel_metrics(recs)["AP"], **teq_diag(fp_tot, cap, grid, i, n_prefix)}
        if i is not None:
            e |= stats_at(tabs[a], i, comps, n_f)
            e["fp_sum_minus_cap"] = e["fp_sum"] - cap
            if check_official:
                max_dev = max(max_dev, official_check_ext(recs, i, e))
        pts[a] = e
        c = stats_at(tabs[a], i_common, comps, n_f)
        common[a] = {k: c[k] for k in ("f1_mean", "recall_small", "fp_per_frame")} | {
            "fp_ratio_vs_base": c["fp_per_frame"] / pts[BASE]["fp_per_frame"] if pts[BASE]["fp_per_frame"] else math.nan}
    if check_official and not max_dev <= 1e-12:
        raise AssertionError(f"vectorised statistics differ from the official ones by {max_dev}")
    # ---- bootstrap (paired sequence blocks, thresholds fixed on the full run)
    w = DA.block_weights(list(seq_ids), n_boot, seed)
    wc = w[:, comps["frame"]]
    reps: dict[str, dict[str, np.ndarray]] = {}
    for a, tab in [(BASE, base_tab), *tabs.items()]:
        i = pts[a]["t_index"]
        if i is None:
            continue
        reps[a] = {"f1_mean": G2A.f1_w(w, tab, i),
                   "recall_small": G2A.recall_w(wc, comps["small"], tab["hit_frac"][:, i])}
    status = {a: e["status"] for a, e in pts.items()}
    eligible_cost = {a: bool(sel[a]["cost_mean"] <= EFF_COST_MAX) for a in sel}
    out_claims: dict[str, Any] = {}
    for name, spec in claims.items():
        tests: dict[str, dict[str, Any]] = {}
        grd: dict[str, dict[str, Any]] = {}
        for a, c in spec["pairs"]:
            key = f"{a}|{c}"
            ok = a in reps and c in reps
            grd[key] = guards(pts[a], pts[c]) if ok else {"ok": False}
            for s in spec["stats"]:
                tests[f"{key}|{s}"] = (pair_test(reps[a][s], reps[c][s], pts[a][s] - pts[c][s], spec["kind"]) if ok else
                                       {"delta": math.nan, "ci95_lo": math.nan, "ci95_hi": math.nan, "p_one_sided": 1.0})
        ph = G2A.holm({k: t["p_one_sided"] for k, t in tests.items()})
        for k, t in tests.items():
            t["p_holm"] = ph[k]
            t["pass"] = test_passes(spec["kind"], t)
        elig = ({a: eligible_cost.get(a, False) for a, _ in spec["pairs"]} if name in ELIGIBLE_COST_CLAIMS else {})
        dec = decide_claim(spec, status, tests, grd, elig)
        out_claims[name] = {"kind": spec["kind"], "pairs": [f"{a}|{c}" for a, c in spec["pairs"]],
                            "stats": list(spec["stats"]), "n_tests": len(tests), "tests": tests, "guards": grd,
                            "eligible_cost": elig, **apply_latency(spec, dec, lat)}
    return {"n_frames": n_f, "n_components": int(len(comps["sizes"])), "n_small": int(comps["small"].sum()),
            "n_large": int(comps["large"].sum()), "n_sequences": len(dict.fromkeys(seq_ids)),
            "n_per_bin": {b: int((comps["bins"] == b).sum()) for b in comps["bin_names"]},
            "grid": [grid[0], grid[-1], len(grid)], "n_prefix": n_prefix, "cap": cap, "cap_fp_per_frame": cap / 11 / n_f,
            "operating_points": pts, "common_threshold": {"t": T_COMMON, "arms": common},
            "selection": dict(sel), "official_max_abs_dev": max_dev, "claims": out_claims,
            "bootstrap": {"n_boot": n_boot, "seed": seed, "mode": "fixed"},
            "summary": {k: v["final"] for k, v in out_claims.items()}}


# --------------------------------------------------------------------------------------------------- inputs
def require_clean(dirty: Any, where: str) -> None:
    if dirty is not False:
        raise SystemExit(f"refusing: {where} git tree dirty or unknown ({dirty!r})")


def gate_run(cfg: Mapping[str, Any], mode: str, dirty: Any) -> None:
    """Called before any input is read. Decisive split: online Forge + clean tree only (audit #35 obs. 1), so its
    verdict cannot be computed from local-only pins or without a Forge record."""
    if cfg["role"] == "decisive":
        if mode != "online":
            raise SystemExit(f"refusing: the decisive split needs --mode online (got {mode!r}; audit #35 obs. 1)")
        require_clean(dirty, "decisive analysis")
    elif mode != "disabled":
        require_clean(dirty, "analysis (the analysis code must be committed first: R3)")


def producer_pins(cfg: Mapping[str, Any]) -> dict[str, str]:
    pins = dict(cfg["producer_sha256"])
    missing = [p for p, s in pins.items() if not s]
    if missing:
        raise SystemExit(f"producer sha not pinned yet for this split: {missing} (pin-only commit after the run)")
    if any(pins.get(p) != s for p, s in CORE_SHA256.items()):
        raise SystemExit("producer pins: the arm modules must be the AMD-METHOD-V-01c-3 ones on every split")
    return pins


def code_free_diff(shas: Sequence[str]) -> list[str]:
    """Files changed between consecutive worker commits; raises if one is code (audit iter #24 op. 3)."""
    shas = sorted(set(shas))
    changed: list[str] = []
    if len(shas) < 2:
        return changed
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=WS, capture_output=True, text=True,
                         check=True).stdout.strip()
    pre = str(WS.relative_to(top)) + "/" if WS != Path(top) else ""
    for a, b in zip(shas, shas[1:]):
        changed += subprocess.run(["git", "diff", "--name-only", a, b], cwd=WS, capture_output=True, text=True,
                                  check=True).stdout.split()
    code = [c for c in changed if c.removeprefix(pre).startswith(G2A.CODE_DIRS)]
    if code:
        raise SystemExit(f"code changed between worker commits: {code}")
    return changed


def manifest_items(cfg: Mapping[str, Any], root: Path = WS) -> list[dict[str, Any]]:
    p = root / cfg["manifest"]
    if sha256_file(p) != cfg["manifest_sha256"]:
        raise SystemExit(f"{p}: sha256 != pin")
    return json.loads(p.read_text(encoding="utf-8"))["items"]


def check_arm_shards(shards: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any], ids: Sequence[str],
                     *, check_git: bool = True) -> dict[str, Any]:
    pins = producer_pins(cfg)
    dirty = [s.get("shard_index") for s in shards if s.get("worker_git_dirty") is not False]
    if dirty:
        raise SystemExit(f"arm shards {dirty}: worker_git_dirty is not False")
    for k in SHARD_SAME_KEYS:
        if len({json.dumps(s.get(k), sort_keys=True) for s in shards}) != 1:
            raise SystemExit(f"arm shards disagree on {k!r}")
    h = shards[0]
    if h["manifest_sha256"] != cfg["manifest_sha256"]:
        raise SystemExit("arm shards: manifest differs from the split pin")
    if list(h["arms"]) != list(ARMS) or [float(t) for t in h["cal_thresholds"]] != split_grid(cfg):
        raise SystemExit(f"arm shards: arms / grid differ from AMD-METHOD-V-01a / the split grid {cfg['grid']!r}")
    for p, sha in pins.items():
        if h["code_sha256"].get(p) != sha:
            raise SystemExit(f"producer {p}: header sha != pin")
    if [int(s["shard_index"]) for s in shards] != list(range(int(h["num_shards"]))):
        raise SystemExit("arm shards: indices")
    need = set(cfg["r1_keys"])
    bad_r1 = [s["shard_index"] for s in shards if not (s.get("all_ok") is True and s.get("R1_ok") and
                                                       need <= set(s["R1_ok"]) and
                                                       all(v is True for v in s["R1_ok"].values()))]
    if bad_r1:
        raise SystemExit(f"arm shards {bad_r1}: R1 / all_ok not passed")
    seen: list[str] = []
    for s in shards:
        rid = [r["image_id"] for r in s["records"]]
        if rid != list(s["image_ids"]):
            raise SystemExit(f"arm shard {s['shard_index']}: records != header image ids")
        seen += rid
    if seen != list(ids):
        raise SystemExit(f"n_evaluated {len(seen)} != len(manifest) {len(ids)} (or order differs)")
    shas = [s["worker_git_sha"] for s in shards]
    changed = code_free_diff(shas) if check_git else []
    return {"worker_git_shas": sorted(set(shas)), "files_changed_between_workers": changed,
            "plan_sha256": h["plan_sha256"], "fit_json_sha256": h["fit_json_sha256"],
            "vram_peak_alloc_gib": [s.get("vram_peak_alloc_gib") for s in shards]}


def load_arms(cfg: Mapping[str, Any], ids: Sequence[str], root: Path = WS) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from roadobs.frame_records import read_shard

    pins = cfg["arms_shards"]
    if not pins:
        raise SystemExit("the arm shards of this split are not pinned yet (pin-only commit after the run)")
    shards = []
    for k, sha in sorted(pins.items()):
        p = root / cfg["arms_dir"] / f"shard-{k:02d}of{len(pins):02d}.json.gz"
        if sha256_file(p) != sha:
            raise SystemExit(f"{p}: sha256 != pin")
        shards.append(read_shard(p))
    prov = check_arm_shards(shards, cfg, ids)
    prov["arms_shard_sha256"] = {str(k): v for k, v in pins.items()}
    return [r for s in shards for r in s["records"]], prov


def load_base(cfg: Mapping[str, Any], items: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    from roadobs.frame_records import read_shard

    ids = [it["image_id"] for it in items]
    if cfg["base"] == "hg2-raw":
        recs, prov = G2A.load_merged()                 # sha pins + provenance + R1' of the H-g2 shards
        if [r["image_id"] for r in recs] != ids:
            raise SystemExit("H-g2 records are not the manifest in order")
        base = [r["raw"] for r in recs]
        if any(len(b["seg"]) != 1 for b in base):
            raise SystemExit("H-g2 raw records must hold exactly t*")
        return base, 0, {"source": "H-g2 raw at t*", "shard_sha256": G2A.SHARD_SHA256, "R1p_ok": prov["R1p_ok"]}
    if cfg["base"] == "d1-z1-roi":
        p = WS / cfg["base_path"]
        if sha256_file(p) != cfg["base_sha256"]:
            raise SystemExit(f"{p}: sha256 != pin")
        sh = read_shard(p)
        ti = int(cfg["base_t_index"])
        if not (sh["manifest_sha256"] == cfg["manifest_sha256"] and sh["worker_git_dirty"] is False and
                float(sh["z"]) == 1.0 and int(sh["t_star_index"]) == ti and sh["thresholds"][ti] == sh["t_star"]):
            raise SystemExit("D1 z1-roi header differs from the pin (manifest / clean worker / z / t* index)")
        if [r["image_id"] for r in sh["records"]] != ids:
            raise SystemExit("D1 z1-roi records are not the manifest in order")
        return sh["records"], ti, {"source": "D1 z1-roi at t*", "base_sha256": cfg["base_sha256"], "t_star": sh["t_star"]}
    raise ValueError(cfg["base"])


def _pct(x: Sequence[float]) -> tuple[float, float]:
    """p50 / p95 exactly as ``roadobs.profiling.LatencyStats.from_samples``."""
    a = np.asarray(x, dtype=np.float64)
    return float(np.percentile(a, 50)), float(np.percentile(a, 95))


def _close(a: Any, b: float) -> bool:
    return isinstance(a, (int, float)) and math.isfinite(float(a)) and abs(float(a) - b) <= LAT_REL_TOL * max(1.0, abs(b))


def validate_latency(doc: Mapping[str, Any], cfg: Mapping[str, Any], manifest_ids: Sequence[str]
                     ) -> dict[str, dict[str, float]]:
    """Format of the V-01c-2b-3 ABAB JSON (audit #35 obs. 2). Every ratio is recomputed from the raw per-frame samples;
    a stated statistic that disagrees with its samples is refused. Returns ``{arm: {ratio_p50, ratio_p95}}``."""
    def bad(msg: str) -> SystemExit:
        return SystemExit(f"ABAB JSON refused: {msg}")

    if doc.get("step") != LAT_STEP:
        raise bad(f"step {doc.get('step')!r} != {LAT_STEP!r}")
    proto = doc.get("protocol")
    if not isinstance(proto, Mapping) or dict(proto) != LAT_PROTOCOL:
        raise bad(f"protocol != {LAT_PROTOCOL} (got {proto!r})")
    if doc.get("manifest_sha256") != cfg["manifest_sha256"]:
        raise bad("manifest differs from the split pin")
    n = int(LAT_PROTOCOL["n_frames"])
    if list(doc.get("frame_ids", [])) != list(manifest_ids[:n]):
        raise bad(f"frame_ids != the first {n} manifest frames in order")
    if doc.get("worker_git_dirty") is not False or not doc.get("worker_git_sha"):
        raise bad("worker git tree dirty / unknown")
    code = doc.get("code_sha256") or {}
    if any(code.get(p) != s for p, s in CORE_SHA256.items()):
        raise bad("arm modules (code_sha256) differ from the pinned producer: B is not the analysed arm")
    if "cuda" not in str(doc.get("device", "")):
        raise bad(f"device {doc.get('device')!r} is not CUDA")
    arms = doc.get("arms")
    if not isinstance(arms, Mapping) or not set(LAT_ARMS_REQUIRED) <= set(arms) or not set(arms) <= set(LAT_ARMS_ALLOWED):
        raise bad(f"arms must cover {LAT_ARMS_REQUIRED} within {LAT_ARMS_ALLOWED} (got {sorted(arms or {})})")
    out: dict[str, dict[str, float]] = {}
    for a, r in arms.items():
        sa, sb = r.get("samples_a_ms"), r.get("samples_b_ms")
        if not (isinstance(sa, list) and isinstance(sb, list) and len(sa) == len(sb) == n):
            raise bad(f"{a}: need {n} timed samples for A and for B")
        if not (np.isfinite(np.asarray(sa, dtype=np.float64)).all() and np.isfinite(np.asarray(sb, dtype=np.float64)).all()
                and min(sa) > 0 and min(sb) > 0):
            raise bad(f"{a}: non-finite / non-positive sample")
        (a50, a95), (b50, b95) = _pct(sa), _pct(sb)
        want = {"p50_a_ms": a50, "p95_a_ms": a95, "p50_b_ms": b50, "p95_b_ms": b95,
                "ratio_p50": b50 / a50, "ratio_p95": b95 / a95}
        wrong = [k for k, v in want.items() if not _close(r.get(k), v)]
        if wrong:
            raise bad(f"{a}: stated {wrong} disagree with the samples")
        out[a] = {"ratio_p50": want["ratio_p50"], "ratio_p95": want["ratio_p95"]}
    return out


def load_latency(path: str | None, cfg: Mapping[str, Any], manifest_ids: Sequence[str]
                 ) -> tuple[dict[str, Any] | None, str | None]:
    """Sha-pinned (``cfg['latency_sha256']``, pin-only commit after the ABAB job) + format-validated."""
    if not path:
        return None, None
    p = Path(path) if Path(path).is_absolute() else WS / path
    if not cfg.get("latency_sha256"):
        raise SystemExit("refusing --latency: the ABAB JSON of this split is not pinned (pin-only commit first)")
    sha = sha256_file(p)
    if sha != cfg["latency_sha256"]:
        raise SystemExit(f"{p}: sha256 != the ABAB pin")
    return validate_latency(json.loads(p.read_text(encoding="utf-8")), cfg, manifest_ids), sha


# --------------------------------------------------------------------------------------------------- run
def forge_metrics(res: Mapping[str, Any]) -> dict[str, float]:
    m: dict[str, float] = {"cap": float(res["cap"]), "n_small": float(res["n_small"]), "n_large": float(res["n_large"]),
                           "seconds": float(res.get("seconds", 0.0))}
    for c, v in res["claims"].items():
        m[f"{c}_pass"] = float(v["final"] == "PASS")
        m[f"{c}_grid_edge"] = float(v["final"] == "GRID_EDGE")
        for k, t in v["tests"].items():
            kk = k.replace("|", "__")
            m |= {f"{c}__{kk}__d": float(t["delta"]), f"{c}__{kk}__lo": float(t["ci95_lo"]),
                  f"{c}__{kk}__p_holm": float(t["p_holm"])}
    for a, e in res["operating_points"].items():
        keys = ("t_eq", "f1_mean", "recall_small", "recall_large", "fp_per_frame", "AP")
        if a != BASE:
            keys += ("fp_sum_minus_cap",) + (("t_eq_prefix49",) if res.get("n_prefix") else ())
        for k in keys:
            v = e.get(k)
            m[f"{a}_{k}"] = math.nan if v is None else float(v)
    return m


def forge_upload(out: Mapping[str, Any], out_path: Path, prov: Any, *, split: str, agent: str, mode: str,
                 per_image: Sequence[Mapping[str, Any]], run_dir: Path | None = None) -> tuple[str | None, str | None]:
    from roadobs.tracking import ForgeRun

    require_clean(prov.git_dirty, "upload")
    if prov.manifest_sha256 != SPLITS[split]["manifest_sha256"]:
        raise SystemExit("upload: provenance manifest differs from the split pin")
    metrics = forge_metrics(out)
    nan_keys = [k for k, v in metrics.items() if isinstance(v, float) and math.isnan(v)]
    cfg = {"hypothesis": HYP, "kind": "H-v1-analysis", "step": STEP, "rule_commit": RULE_COMMIT, "role": out["role"],
           "script_sha256": out["script_sha256"], "inputs": out["inputs"], "summary": out["summary"]}
    with ForgeRun(stage="debug", task_id=f"METHOD-{HYP}-analysis-{split}", agent=agent, split=split,
                  prereg_id="METHOD", provenance=prov, mode=mode, run_dir=run_dir,  # type: ignore[arg-type]
                  tags=("method:voi", f"hyp:{HYP}", f"step:{STEP}", f"role:{out['role']}"), config=cfg) as run:
        run.log_artifact_file(out_path, name=f"METHOD-{HYP}-analysis-{split}", artifact_type="diagnostic")
        run.finalize(n_evaluated=int(out["n_frames"]), n_manifest=int(out["n_manifest"]), metrics=metrics,
                     per_image=per_image, allow_nan_keys=nan_keys)
        return run.run_id, run.url


def per_image_rows(base_recs: Sequence[Mapping[str, Any]], arm_recs: Mapping[str, Sequence[Mapping[str, Any]]],
                   pts: Mapping[str, Mapping[str, Any]], base_t: int) -> list[dict[str, Any]]:
    rows = []
    for f, b in enumerate(base_recs):
        row: dict[str, Any] = {"image_id": b["image_id"], "seq_id": b["seq_id"], "fp_base": int(sum(b["seg"][base_t]["fp"]))}
        for a in ("voi_K41", "voi_K18", "band", "unc_K41", "uniform_K41"):
            i = pts[a]["t_index"]
            row[f"fp_{a}"] = None if i is None else int(sum(arm_recs[a][f]["seg"][i]["fp"]))
        rows.append(row)
    return rows


def cmd_run(args: argparse.Namespace) -> int:
    from roadobs.tracking import collect_provenance, git_state

    t0 = time.time()
    cfg = SPLITS[args.split]
    git_sha, dirty = git_state(WS)
    gate_run(cfg, args.mode, dirty)                     # before any input is read (audit #35 obs. 1)
    items = manifest_items(cfg)
    ids = [it["image_id"] for it in items]
    lat, lat_sha = load_latency(args.latency, cfg, ids)
    frames, prov_arms = load_arms(cfg, ids)
    base, base_t, prov_base = load_base(cfg, items)
    arm_recs = {a: [f["arms"][a] for f in frames] for a in ARMS}
    sel = selection_summary(frames, ARMS)
    grid = split_grid(cfg)
    res = analyze_core(base, base_t, arm_recs, grid, [it["seq_id"] for it in items], sel, lat=lat,
                       n_prefix=N_PREFIX if len(grid) > N_PREFIX else None)
    sanity = {k: res[k if k != "n_seq" else "n_sequences"] == cfg[k] for k in ("n_frames", "n_seq", "n_small", "cap")}
    if not all(sanity.values()):
        raise SystemExit(f"sanity against the rule failed: {sanity}")
    out = {"hypothesis": HYP, "step": STEP, "rule_commit": RULE_COMMIT, "split": args.split, "role": cfg["role"],
           "git_sha": git_sha, "git_dirty": dirty, "script_sha256": sha256_file(Path(__file__).resolve()),
           "g2_analyze_sha256": sha256_file(WS / "scripts/method_g2_analyze.py"),
           "d1_analysis_sha256": sha256_file(WS / "src/roadobs/d1_analysis.py"), "grid_name": cfg["grid"],
           "inputs": {"arms": prov_arms, "base": prov_base, "latency_sha256": lat_sha}, "n_manifest": len(ids),
           "sanity": sanity, **res, "seconds": round(time.time() - t0, 1)}
    p = WS / OUT_DIR / f"METHOD-{HYP}-{args.split}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"split": args.split, "role": cfg["role"], "summary": res["summary"],
                      "out_sha256": sha256_file(p)}, indent=1), flush=True)
    if args.mode == "disabled":
        return 0
    prov = collect_provenance(manifest_path=WS / cfg["manifest"])
    run_id, url = forge_upload(out, p, prov, split=args.split, agent=args.agent, mode=args.mode,
                               per_image=per_image_rows(base, arm_recs, res["operating_points"], base_t))
    print(f"[{HYP}] Logged to Forge: run_id={run_id} url={url}", flush=True)
    return 0


# --------------------------------------------------------------------------------------------------- self-test
T_STAR_SYNTH: Final[float] = -3.5


def _synth_frame(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """G2A-like frame whose FP count rises right below ``t*`` (as on real road maps): per frame one *hard* FP blob
    (-2.8, above ``t*``, counted in ``cap``) and 1-2 *cliff* blobs (-3.6, just below ``t*``), all low in the image.
    Far small obstacles (-5.2) are missed at ``t*``; the near small one (1.0) and the large one (2.0) are hit.
    Returns label, raw llr, near-small mask."""
    H, W, V = G2A.H, G2A.W, G2A.VOID_ROWS
    lbl = np.zeros((H, W), dtype=np.int64)
    lbl[:V] = 255
    s = -10.0 + np.kron(rng.normal(0, 0.8, (H // 8, W // 8)), np.ones((8, 8))) + rng.normal(0, 0.05, (H, W))
    for _ in range(3):
        e = int(rng.integers(8, 15))
        r0, c0 = int(rng.integers(V + 2, 40 - e)), int(rng.integers(2, W - e - 2))
        lbl[r0:r0 + e, c0:c0 + e] = 1
        s[r0:r0 + e, c0:c0 + e] = -5.2 + rng.normal(0, 0.1, (e, e))
    near = np.zeros((H, W), dtype=bool)
    e = int(rng.integers(10, 20))
    r0, c0 = int(rng.integers(50, H - e - 2)), int(rng.integers(2, W - e - 2))
    lbl[r0:r0 + e, c0:c0 + e] = 1
    near[r0:r0 + e, c0:c0 + e] = True
    s[r0:r0 + e, c0:c0 + e] = 1.0 + rng.normal(0, 0.1, (e, e))
    if rng.random() < 0.5:
        r0, c0 = 44, int(rng.integers(2, W - 42))
        blk = lbl[r0:r0 + 36, c0:c0 + 36]
        lbl[r0:r0 + 36, c0:c0 + 36] = np.where(blk == 0, 1, blk)
        s[r0:r0 + 36, c0:c0 + 36] = np.where(near[r0:r0 + 36, c0:c0 + 36], s[r0:r0 + 36, c0:c0 + 36], 2.0)
    for k, val in enumerate([-2.8] + [-3.6] * int(rng.integers(1, 3))):
        for _ in range(20):
            r0, c0 = int(rng.integers(62, H - 12)), int(rng.integers(2, W - 12))
            if (lbl[r0 - 1:r0 + 11, c0 - 1:c0 + 11] == 0).all() and (s[r0 - 1:r0 + 11, c0 - 1:c0 + 11] < -6).all():
                s[r0:r0 + 10, c0:c0 + 10] = val
                break
    s[lbl == 255] = -12.0
    return lbl, s.astype(np.float32), near


HI_SHIFT: Final[float] = 7.0        # "hi" map = ref + 7: FP far above cap at t = 4, t_eq = 9.0 on arm_grid()


def _synth(n_seq: int, per_seq: int, seed: int, t_star: float = T_STAR_SYNTH, ext: bool = False
           ) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], list[float], dict[str, list[dict[str, Any]]]]:
    """Baseline raw records at ``t*`` + calibrated-scale arm records on the 49-threshold grid; with ``ext`` also the
    same maps (+ ``hi``) on the 101-threshold ``arm_grid()``, each through its own ``make_record`` call."""
    from scipy import ndimage

    from roadobs.frame_records import make_record
    from roadobs.method import g_maps as GM
    from roadobs.method import grid_v01c as GV

    grid = GM.cal_grid()
    grid_x = GV.arm_grid()
    rng = np.random.default_rng(seed)
    rows = np.arange(G2A.H, dtype=np.float64)[:, None]
    bump = np.clip((40.0 - rows) / 28.0, -1.0, 1.0)            # +1 far rows .. -1 near rows
    base: list[dict[str, Any]] = []
    maps: dict[str, list[dict[str, Any]]] = {k: [] for k in ("ref", "pos", "zero", "rev", "bad", "lo", "kill_large")}
    maps_x: dict[str, list[dict[str, Any]]] = {k: [] for k in (*maps, "hi")} if ext else {}
    for q in range(n_seq):
        for j in range(per_seq):
            lbl, s, near = _synth_frame(rng)
            iid, sid = f"synth_{q:03d}_{j}", f"seq_{q:03d}"
            ref = 0.67 * s.astype(np.float64) + 3.94
            lab, n = ndimage.label(lbl == 1, structure=np.ones((3, 3), dtype=bool))
            big = np.isin(lab, [k for k in range(1, n + 1) if (lab == k).sum() >= 1024])
            cand = {"ref": ref, "pos": ref + 1.6 * bump, "zero": ref + 0.5, "rev": ref - 1.6 * bump,
                    "bad": ref - 12.0 * near, "lo": ref - 30.0, "kill_large": ref + 1.6 * bump - 12.0 * big}
            for k, c in cand.items():
                maps[k].append(make_record(c, lbl, grid, image_id=iid, seq_id=sid, exact_ap=False))
            if ext:
                for k, c in (cand | {"hi": ref + HI_SHIFT}).items():
                    maps_x[k].append(make_record(c, lbl, grid_x, image_id=iid, seq_id=sid, exact_ap=False))
            base.append(make_record(s, lbl, [t_star], image_id=iid, seq_id=sid, exact_ap=False))
    return base, maps, grid, maps_x


def _strip(rec: Mapping[str, Any], n_thr: int | None = None) -> str:
    """Record without its wall-clock field (and cut to the first ``n_thr`` thresholds), for exact comparison."""
    r = {k: v for k, v in rec.items() if k != "record_cpu_ms"}
    if n_thr is not None:
        r["seg"] = r["seg"][:n_thr]
    return json.dumps(r, sort_keys=True, allow_nan=True)


def _cut(recs: Sequence[Mapping[str, Any]], n_thr: int) -> list[dict[str, Any]]:
    return [{**r, "seg": r["seg"][:n_thr]} for r in recs]


def _lat_doc(ids: Sequence[str], seed: int = 3) -> dict[str, Any]:
    """A valid V-01c-2b-3 ABAB JSON on synthetic samples (format test only)."""
    rng = np.random.default_rng(seed)
    n = int(LAT_PROTOCOL["n_frames"])
    arms: dict[str, Any] = {}
    for k, a in enumerate(LAT_ARMS_ALLOWED):
        sa = [float(v) for v in 7300.0 + rng.normal(0, 40, n)]
        sb = [float(v) for v in (7300.0 * (1.1 - 0.2 * k)) + rng.normal(0, 40, n)]
        (a50, a95), (b50, b95) = _pct(sa), _pct(sb)
        arms[a] = {"samples_a_ms": sa, "samples_b_ms": sb, "p50_a_ms": a50, "p95_a_ms": a95, "p50_b_ms": b50,
                   "p95_b_ms": b95, "ratio_p50": b50 / a50, "ratio_p95": b95 / a95}
    return {"step": LAT_STEP, "protocol": json.loads(json.dumps(LAT_PROTOCOL)),
            "manifest_sha256": SPLITS["dev-real"]["manifest_sha256"], "frame_ids": list(ids[:n]),
            "worker_git_sha": "0" * 40, "worker_git_dirty": False, "device": "cuda:0 NVIDIA H200-17C",
            "code_sha256": {**CORE_SHA256, DRIVER: "d" * 64}, "arms": arms}


def _assign(maps: Mapping[str, list[dict[str, Any]]], **over: str) -> dict[str, list[dict[str, Any]]]:
    a = {"uniform_K41": "ref", "sahi": "ref", "uniform_K18": "zero", "const_K41": "zero", "band": "bad",
         "unc_K41": "ref", "voi_K41": "pos", "const_K18": "ref", "unc_K18": "rev", "voi_K18": "ref",
         "oracle_K41": "pos"} | over
    return {arm: maps[k] for arm, k in a.items()}


def _sel(**cost: float) -> dict[str, dict[str, Any]]:
    c = {"uniform_K41": 44, "sahi": 29, "uniform_K18": 20, "band": 6.8} | cost
    return {a: {"cost_mean": float(c.get(a, 22 if a.endswith("K18") else 45))} for a in ARMS}


def cmd_self_test(_args: argparse.Namespace) -> int:
    from roadobs.method import arms as AR
    from roadobs.method import fusion as FU
    from roadobs.method import g_maps as GM

    t0 = time.time()
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    # ---- pins and constants (no arm record is parsed: only file hashes and the 421-byte worker JSONs)
    checks["arms_eq_arm_order"] = tuple(AR.ARM_ORDER) == ARMS and set(AR.DEPLOYABLE) == set(ARMS) - {"oracle_K41"}
    grid = GM.cal_grid()
    t_fin = FU.load_params("final").t
    checks["t_common_nearest_grid"] = T_COMMON in grid and min(grid, key=lambda g: abs(g - t_fin)) == T_COMMON
    syn = SPLITS["dev-synth"]
    wj = [json.loads((WS / syn["arms_dir"] / f"worker-{k:02d}of04.json").read_text()) for k in range(4)]
    checks["devsynth_pins_eq_files_and_workers"] = all(
        sha256_file(WS / syn["arms_dir"] / f"shard-{k:02d}of04.json.gz") == syn["arms_shards"][k] == wj[k]["shard_sha256"]
        and wj[k]["all_ok"] is True and wj[k]["worker_git_dirty"] is False for k in range(4))
    real = SPLITS["dev-real"]
    checks["devreal_base_and_manifest_pins"] = (sha256_file(WS / real["base_path"]) == real["base_sha256"] and
                                                sha256_file(WS / real["manifest"]) == real["manifest_sha256"] and
                                                sha256_file(WS / syn["manifest"]) == syn["manifest_sha256"])
    # arm modules + grid pinned against the working tree; the DEV-synth driver against its worker commit (the DEV-real
    # driver of V-01c-2b-2' replaces the file, AMD-METHOD-V-01c-3b)
    drv = subprocess.run(["git", "show", f"{DEVSYNTH_DRIVER_COMMIT}:./{DRIVER}"], cwd=WS, capture_output=True,
                         check=True).stdout
    checks["producer_pins_eq_files"] = (all(sha256_file(WS / p) == s for p, s in CORE_SHA256.items()) and
                                        sha256_file(WS / "src/roadobs/method/grid_v01c.py") == GRID_V01C_SHA256 and
                                        hashlib.sha256(drv).hexdigest() == PRODUCER_SHA256[DRIVER])
    # DEV-real shards pinned after the run (pin-only commit): pins = files = worker JSONs (clean, all_ok, own index);
    # refusal of unpinned shards checked on an explicit config (as for the driver pin)
    wr = [json.loads((WS / real["arms_dir"] / f"worker-{k:02d}of04.json").read_text()) for k in range(4)]
    checks["devreal_pins_eq_files_and_workers"] = sorted(real["arms_shards"]) == [0, 1, 2, 3] and all(
        sha256_file(WS / real["arms_dir"] / f"shard-{k:02d}of04.json.gz") == real["arms_shards"][k] == wr[k]["shard_sha256"]
        and wr[k]["all_ok"] is True and wr[k]["worker_git_dirty"] is False and wr[k]["shard_index"] == k
        and wr[k]["split"] == "dev-real" for k in range(4)) and sum(w["n_frames"] for w in wr) == real["n_frames"]
    try:
        load_arms({**real, "arms_shards": None}, [])
        checks["devreal_unpinned_refused"] = False
    except SystemExit:
        checks["devreal_unpinned_refused"] = True
    # DEV-real driver pinned BEFORE the GPU job (audit #38 obs. 1): the pin = the driver file in this tree (which the
    # workers hash into their headers); refusal of an unpinned driver checked on an explicit config
    try:
        checks["devreal_driver_pin_eq_file"] = (producer_pins(real)[DRIVER] == sha256_file(WS / DRIVER)
                                                == real["producer_sha256"][DRIVER])
    except SystemExit:
        checks["devreal_driver_pin_eq_file"] = False
    try:
        producer_pins({**real, "producer_sha256": {**real["producer_sha256"], DRIVER: None}})
        checks["devreal_driver_unpinned_refused"] = False
    except SystemExit:
        checks["devreal_driver_unpinned_refused"] = True
    checks["split_grids"] = (split_grid(syn) == list(grid) and len(split_grid(real)) == 101 and
                             split_grid(real)[:N_PREFIX] == list(grid) and len(grid) == N_PREFIX)
    # gate_run truth table (audit #35 obs. 1): decisive = online + clean only; informative disabled may be dirty
    gates = {}
    for role_cfg, mode, dirty in ((real, "online", False), (real, "disabled", False), (real, "offline", False),
                                  (real, "online", True), (real, "online", None), (syn, "disabled", True),
                                  (syn, "online", True), (syn, "online", False)):
        try:
            gate_run(role_cfg, mode, dirty)
            gates[f"{role_cfg['role']}|{mode}|{dirty}"] = "ok"
        except SystemExit:
            gates[f"{role_cfg['role']}|{mode}|{dirty}"] = "refused"
    info["gate_run"] = gates
    checks["gate_run_truth_table"] = list(gates.values()) == ["ok", "refused", "refused", "refused", "refused", "ok",
                                                              "refused", "ok"]
    # operating point on the 101-point grid through the analyzer's own functions (audit #37 obs. 3)
    gx = split_grid(real)
    fp_mono = np.asarray([max(0.0, 30.0 - 2.0 * x) for x in gx])
    fp_rise = np.asarray([v if not 6.0 <= x <= 7.0 else 27.0 for x, v in zip(gx, fp_mono)])
    op = G2A.operating_point
    dr = teq_diag(fp_rise, 26, gx, op(fp_rise, 26)[0], N_PREFIX)
    checks["op101_real_functions"] = (
        op(fp_mono[:N_PREFIX], 26)[0] == op(fp_mono, 26)[0] == gx.index(2.0) and
        op(fp_mono[:N_PREFIX], 10) == (None, "INFEASIBLE") and gx[op(fp_mono, 10)[0]] == 10.0 and
        op(fp_mono, 10)[1] == "OK" and gx[op(fp_rise, 26)[0]] == 7.5 and
        dr["t_eq_prefix49"] == 2.0 and dr["t_eq_moved_by_extension"] and dr["grid_step_at_t_eq"] == 0.5 and
        dr["fp_prev_minus_cap"] == 1 and
        not teq_diag(fp_mono, 26, gx, op(fp_mono, 26)[0], N_PREFIX)["t_eq_moved_by_extension"] and
        "t_eq_prefix49" not in teq_diag(fp_mono[:N_PREFIX], 26, grid, op(fp_mono[:N_PREFIX], 26)[0], N_PREFIX))
    info["op101_rise"] = dr
    info["worker_diff"] = code_free_diff(sorted({w["worker_git_sha"] for w in wj}))
    checks["real_worker_diff_code_free"] = len(info["worker_diff"]) == 3 and all("/coord/" in f or f.startswith("coord/")
                                                                                for f in info["worker_diff"])
    try:
        code_free_diff(["82a0770", "913b176"])
        checks["code_diff_caught"] = False
    except SystemExit:
        checks["code_diff_caught"] = True
    # ---- pure functions: tests, guards, claim decision, latency
    t_sup = {"delta": 0.02, "ci95_lo": 0.001, "p_holm": 0.01}
    checks["sup_truth_table"] = (test_passes("sup", t_sup) and not test_passes("sup", {**t_sup, "delta": 0.009}) and
                                 not test_passes("sup", {**t_sup, "ci95_lo": 0.0}) and
                                 not test_passes("sup", {**t_sup, "p_holm": 0.025}) and
                                 not test_passes("sup", {**t_sup, "delta": math.nan}))
    t_ni = {"delta": -0.004, "ci95_lo": -0.009, "p_holm": 0.01}
    checks["ni_truth_table"] = (test_passes("ni", t_ni) and not test_passes("ni", {**t_ni, "ci95_lo": -0.01}) and
                                not test_passes("ni", {**t_ni, "p_holm": 0.03}) and
                                not test_passes("ni", {**t_ni, "ci95_lo": math.nan}))
    pa = {"AP": 0.80, "fp_per_frame": 0.6, "recall_large": 0.90}
    checks["guards"] = (guards(pa, {**pa, "AP": 0.805})["ok"] and not guards(pa, {**pa, "AP": 0.8101})["ap_ok"] and
                        not guards({**pa, "fp_per_frame": 0.71}, pa)["fp_ok"] and guards({**pa, "fp_per_frame": 0.7}, pa)["fp_ok"]
                        and not guards({**pa, "recall_large": 0.879}, pa)["large_ok"] and
                        guards({**pa, "recall_large": math.nan}, {**pa, "recall_large": math.nan})["large_ok"] and
                        not guards({**pa, "recall_large": math.nan}, pa)["large_ok"])
    spec = CLAIMS["C2_efficiency"]
    ok_t = {"pass": True}
    no_t = {"pass": False}
    g_ok, g_bad = {"ok": True}, {"ok": False}
    st = {"voi_K18": "OK", "band": "OK"}
    tt = {"voi_K18|base|f1_mean": ok_t, "band|base|f1_mean": no_t}
    d = decide_claim(spec, st, tt, {"voi_K18|base": g_ok, "band|base": g_ok}, {})
    checks["claim_pass_any_pair"] = d["verdict"] == "PASS" and [p["arm"] for p in d["passing_pairs"]] == ["voi_K18"]
    checks["claim_guard_blocks"] = decide_claim(spec, st, tt, {"voi_K18|base": g_bad, "band|base": g_ok}, {})["verdict"] == "FAIL"
    checks["claim_cost_ineligible"] = decide_claim(spec, st, tt, {"voi_K18|base": g_ok, "band|base": g_ok},
                                                   {"voi_K18": False, "band": True})["verdict"] == "FAIL"
    checks["claim_edge_blocks"] = decide_claim(spec, {**st, "band": "LOWER_EDGE"}, tt,
                                               {"voi_K18|base": g_ok, "band|base": g_ok}, {})["verdict"] == "GRID_EDGE"
    c1 = CLAIMS["C1_eq_budget"]
    dp = {"verdict": "PASS", "passing_pairs": [{"arm": "voi_K41"}]}
    checks["latency_truth_table"] = (
        apply_latency(c1, dp, None)["final"] == "PENDING_LATENCY" and
        apply_latency(c1, dp, {"voi_K41": {"ratio_p50": 1.05}})["final"] == "PASS" and
        apply_latency(c1, dp, {"voi_K41": {"ratio_p50": 1.051}})["final"] == "PASS_FWD_ONLY" and
        apply_latency(c1, {"verdict": "FAIL", "passing_pairs": []}, {"voi_K41": {"ratio_p50": 0.5}})["final"] == "FAIL" and
        apply_latency(spec, {"verdict": "PASS", "passing_pairs": [{"arm": "voi_K18"}, {"arm": "band"}]},
                      {"voi_K18": {"ratio_p95": 0.8}, "band": {"ratio_p95": 0.3}})["final"] == "PASS" and
        apply_latency(spec, {"verdict": "PASS", "passing_pairs": [{"arm": "voi_K18"}]},
                      {"voi_K18": {"ratio_p95": 0.76}})["final"] == "PASS_FWD_ONLY" and
        apply_latency(CLAIMS["C3_mechanism"], dp, None)["final"] == "PASS")
    checks["claim_family_sizes"] = [len(v["pairs"]) * len(v["stats"]) for v in CLAIMS.values()] == [2, 2, 8, 4]
    # ---- synthetic records through the official instancer / segment metrics
    t_star = T_STAR_SYNTH
    base, maps, grid, maps_x = _synth(24, 2, seed=7, t_star=t_star, ext=True)
    seq = [r["seq_id"] for r in base]
    n_f = len(base)
    comps = build_comps(base)
    info["n_components"], info["n_small"], info["n_large"] = (int(len(comps["sizes"])), int(comps["small"].sum()),
                                                              int(comps["large"].sum()))
    dev = 0.0
    for k in ("ref", "pos", "kill_large"):
        tab = G2A.arm_table(maps[k], len(grid))
        for i in range(0, len(grid), 4):
            dev = max(dev, official_check_ext(maps[k], i, stats_at(tab, i, comps, n_f)))
    checks["vectorised_eq_official_incl_large_f175"] = dev <= 1e-12 and info["n_large"] > 0
    info["official_max_abs_dev"] = dev
    # scenario A: positive controls on every claim
    rA = analyze_core(base, 0, _assign(maps), grid, seq, _sel(), n_boot=400)
    info["A"] = {k: (v["final"], [p["pair"] for p in v["passing_pairs"]]) for k, v in rA["claims"].items()}
    checks["A_all_claims_pass"] = rA["summary"] == {"C1_eq_budget": "PENDING_LATENCY", "C2_efficiency": "PENDING_LATENCY",
                                                    "C3_mechanism": "PASS", "C4_vs_uniform": "PASS"}
    checks["A_c2_only_voi_k18"] = [p["arm"] for p in rA["claims"]["C2_efficiency"]["passing_pairs"]] == ["voi_K18"]
    checks["A_fp_le_cap"] = all(e["fp_sum"] <= rA["cap"] for a, e in rA["operating_points"].items() if a != BASE)
    rAl = analyze_core(base, 0, _assign(maps), grid, seq, _sel(), n_boot=400, check_official=False,
                       lat={"voi_K41": {"ratio_p50": 1.2}, "voi_K18": {"ratio_p95": 0.6}})
    checks["A_latency_applied"] = (rAl["summary"]["C1_eq_budget"] == "PASS_FWD_ONLY" and
                                   rAl["summary"]["C2_efficiency"] == "PASS")
    checks["deterministic"] = json.dumps(rAl["claims"]["C3_mechanism"]["tests"], sort_keys=True) == \
        json.dumps(rA["claims"]["C3_mechanism"]["tests"], sort_keys=True)
    one = np.ones((1, n_f))
    i_v = rA["operating_points"]["voi_K41"]["t_index"]
    checks["unit_weight_eq_point"] = abs(float(G2A.f1_w(one, G2A.arm_table(maps["pos"], len(grid)), i_v)[0]) -
                                         rA["operating_points"]["voi_K41"]["f1_mean"]) < 1e-15
    # scenario B: negative controls (monotone shift = exactly zero effect; reversed offset)
    rB = analyze_core(base, 0, _assign(maps, voi_K41="zero", voi_K18="bad"), grid, seq, _sel(), n_boot=400,
                      check_official=False)
    info["B"] = rB["summary"]
    checks["B_all_claims_fail"] = set(rB["summary"].values()) == {"FAIL"}
    checks["B_zero_shift_exact"] = rB["claims"]["C3_mechanism"]["tests"]["voi_K41|unc_K41|f1_mean"]["delta"] == 0.0
    # scenario C: the test passes but the large-object guard fails
    rC = analyze_core(base, 0, _assign(maps, voi_K41="kill_large"), grid, seq, _sel(), n_boot=400, check_official=False)
    c1t = rC["claims"]["C1_eq_budget"]
    info["C"] = {"tests": {k: (round(t["delta"], 4), t["pass"]) for k, t in c1t["tests"].items()},
                 "guard": c1t["guards"]["voi_K41|base"]}
    checks["C_guard_large_blocks"] = (any(t["pass"] for t in c1t["tests"].values()) and
                                      not c1t["guards"]["voi_K41|base"]["large_ok"] and c1t["final"] == "FAIL")
    # scenario D: grid edge; scenario E: C2 cost eligibility
    rD = analyze_core(base, 0, _assign(maps, voi_K41="lo"), grid, seq, _sel(), n_boot=200, check_official=False)
    checks["D_grid_edge"] = (rD["summary"]["C1_eq_budget"] == rD["summary"]["C3_mechanism"] ==
                             rD["summary"]["C4_vs_uniform"] == "GRID_EDGE" and rD["summary"]["C2_efficiency"] != "GRID_EDGE")
    rE = analyze_core(base, 0, _assign(maps), grid, seq, _sel(voi_K18=30.0), n_boot=200, check_official=False)
    checks["E_cost_ineligible_fails"] = rE["summary"]["C2_efficiency"] == "FAIL"
    # scenario F: the same maps on the 101-point arm_grid() (AMD-METHOD-V-01c-3a): prefix bit-identical, same verdicts
    gx = split_grid(real)
    checks["F_prefix_records_bit_identical"] = all(
        _strip(rx, N_PREFIX) == _strip(r) for k in maps for r, rx in zip(maps[k], maps_x[k]))
    rF = analyze_core(base, 0, _assign(maps_x), gx, seq, _sel(), n_boot=400, n_prefix=N_PREFIX)
    opA, opF = rA["operating_points"], rF["operating_points"]
    checks["F_same_t_eq_and_tests_as_49"] = (
        rF["summary"] == rA["summary"] and rF["grid"] == [-2.0, 48.0, 101] and
        all(opF[a]["t_eq"] == opA[a]["t_eq"] and opF[a]["t_eq_prefix49"] == opA[a]["t_eq"] and
            opF[a]["status_prefix49"] == opA[a]["status"] and opF[a]["t_eq_moved_by_extension"] is False for a in ARMS) and
        json.dumps(rF["claims"], sort_keys=True) == json.dumps(rA["claims"], sort_keys=True))
    # scenario G: an arm infeasible at t = 4 (uniform_K18 = ref + 7) is GRID_EDGE on 49 and gets t_eq = 9.0 on 101
    rG49 = analyze_core(base, 0, {**_assign(maps), "uniform_K18": _cut(maps_x["hi"], N_PREFIX)}, grid, seq, _sel(),
                        n_boot=200, check_official=False)
    rG = analyze_core(base, 0, _assign(maps_x, uniform_K18="hi"), gx, seq, _sel(), n_boot=200, n_prefix=N_PREFIX)
    uG = rG["operating_points"]["uniform_K18"]
    info["G"] = {"uniform_K18": {k: uG.get(k) for k in ("status", "t_eq", "status_prefix49", "t_eq_prefix49",
                                                        "fp_sum_minus_cap", "fp_prev_minus_cap", "grid_step_at_t_eq")},
                 "C4_49": rG49["summary"]["C4_vs_uniform"], "C4_101": rG["summary"]["C4_vs_uniform"]}
    checks["G_infeasible_49_feasible_101"] = (
        rG49["operating_points"]["uniform_K18"]["status"] == "INFEASIBLE" and
        rG49["summary"]["C4_vs_uniform"] == "GRID_EDGE" and uG["status"] == "OK" and uG["t_eq"] == 9.0 and
        uG["status_prefix49"] == "INFEASIBLE" and uG["t_eq_moved_by_extension"] is True and
        uG["fp_sum_minus_cap"] <= 0 < uG["fp_prev_minus_cap"] and uG["grid_step_at_t_eq"] == 0.5 and
        rG["summary"]["C4_vs_uniform"] != "GRID_EDGE")
    try:
        analyze_core(base, 0, _assign(maps_x), grid, seq, _sel(), n_boot=50, check_official=False)
        wrong_grid = False
    except AssertionError:
        wrong_grid = True
    try:
        analyze_core(base, 0, _assign(maps_x), [g + 0.01 for g in gx], seq, _sel(), n_boot=50, check_official=False,
                     n_prefix=N_PREFIX)
        wrong_prefix = False
    except ValueError:
        wrong_prefix = True
    checks["F_grid_mismatch_refused"] = wrong_grid and wrong_prefix
    fm = forge_metrics(rG)
    checks["F_forge_metrics_prefix_keys"] = (fm["uniform_K18_t_eq_prefix49"] != fm["uniform_K18_t_eq_prefix49"] and
                                             fm["uniform_K18_t_eq"] == 9.0 and "base_t_eq_prefix49" not in fm and
                                             "voi_K41_t_eq_prefix49" not in forge_metrics(rA))
    # ---- shard loader on synthetic shards (tempdir) + mutations
    from roadobs.frame_records import write_shard
    from roadobs.tracking import ContractError, Provenance

    ids = [r["image_id"] for r in base]
    frames = [{"image_id": iid, "seq_id": seq[f], "arms": {a: rs[f] for a, rs in _assign(maps).items()},
               "selection": {"arms": {a: {"cost": 22, "deploy_cpu_ms": 1.0, "overlap_mean_roi": 1.0,
                                          "fine_frac_roi": 0.5} for a in ARMS}}} for f, iid in enumerate(ids)]
    hdr = {"step": "V-01c-2b-2", "tag": "devsynth-arms", "plan_sha256": "p" * 64, "manifest_sha256": syn["manifest_sha256"],
           "num_shards": 2, "arms": list(ARMS), "deployable": list(AR.DEPLOYABLE), "cal_thresholds": grid,
           "acc_budget_bytes": 1, "params": {}, "fit_json_sha256": "f" * 64, "code_sha256": dict(PRODUCER_SHA256),
           "t_star": t_star, "R1_ok": {"a": True, "b": True, "c": True, "d": True}, "all_ok": True,
           "worker_git_sha": "913b176527d4ce8ab3b18e03a39dc7144348f9e4", "worker_git_dirty": False}
    half = n_f // 2
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cfg = {**syn, "arms_dir": "arms", "arms_shards": {}}
        parts = [(0, ids[:half]), (1, ids[half:])]
        for k, part in parts:
            h = {**hdr, "shard_index": k, "image_ids": part}
            if k == 1:
                h["worker_git_sha"] = "eacddfc0586b81850cd194f7b565b88a27b3fcf5"
            cfg["arms_shards"][k] = write_shard(tdp / "arms" / f"shard-{k:02d}of02.json.gz", h, frames[k * half:(k + 1) * half]
                                                if k == 0 else frames[half:])
        got, pv = load_arms(cfg, ids, root=tdp)
        checks["loader_ok_merge_and_diff"] = ([r["image_id"] for r in got] == ids and
                                              len(pv["files_changed_between_workers"]) == 3)
        sel = selection_summary(got, ARMS)
        checks["selection_summary"] = sel["voi_K41"]["cost_mean"] == 22.0 and sel["band"]["cost_le_N_DD"]

        def caught(fn: Any) -> bool:
            try:
                fn()
            except SystemExit:
                return True
            return False

        checks["loader_sha_pin_caught"] = caught(lambda: load_arms({**cfg, "arms_shards": {0: "0" * 64, 1: cfg["arms_shards"][1]}},
                                                                   ids, root=tdp))
        checks["loader_coverage_caught"] = caught(lambda: load_arms(cfg, ids[::-1], root=tdp))
        sh0 = {**hdr, "shard_index": 0, "image_ids": ids[:half], "records": frames[:half]}
        sh1 = {**hdr, "shard_index": 1, "image_ids": ids[half:], "records": frames[half:]}
        muts = {"dirty": {"worker_git_dirty": True}, "r1": {"R1_ok": {"a": True, "b": False, "c": True, "d": True}},
                "producer": {"code_sha256": {**PRODUCER_SHA256, "src/roadobs/method/arms.py": "0" * 64}},
                "manifest": {"manifest_sha256": "0" * 64}, "arms": {"arms": list(ARMS)[::-1]},
                "grid": {"cal_thresholds": grid[:-1]}}
        res_m = {}
        for name, m in muts.items():
            res_m[name] = caught(lambda m=m: check_arm_shards([{**sh0, **m}, {**sh1, **m}], syn, ids, check_git=False))
        res_m["disagree"] = caught(lambda: check_arm_shards([sh0, {**sh1, "t_star": 0.0}], syn, ids, check_git=False))
        checks["loader_mutations_caught"] = all(res_m.values())
        info["loader_mutations"] = res_m
        checks["loader_clean_passes"] = not caught(lambda: check_arm_shards([sh0, sh1], syn, ids, check_git=False))
        # ---- DEV-real shard headers: arm_grid, R1 a-e, producer incl. grid_v01c + the (future) DEV-real driver pin
        real_p = {**real, "producer_sha256": {**real["producer_sha256"], DRIVER: "d" * 64}}
        hx = {"manifest_sha256": real["manifest_sha256"], "cal_thresholds": gx,
              "code_sha256": dict(real_p["producer_sha256"]), "R1_ok": {k: True for k in "abcde"}}
        rx0, rx1 = {**sh0, **hx}, {**sh1, **hx}
        mx = {"driver_unpinned": lambda: check_arm_shards(
                  [rx0, rx1], {**real, "producer_sha256": {**real["producer_sha256"], DRIVER: None}}, ids,
                  check_git=False),
              "driver_header_ne_pin": lambda: check_arm_shards([rx0, rx1], real, ids, check_git=False),
              "r1_e_missing": lambda: check_arm_shards([{**rx0, "R1_ok": {k: True for k in "abcd"}},
                                                        {**rx1, "R1_ok": {k: True for k in "abcd"}}], real_p, ids,
                                                       check_git=False),
              "grid_49_on_real": lambda: check_arm_shards([{**rx0, "cal_thresholds": grid}, {**rx1, "cal_thresholds": grid}],
                                                          real_p, ids, check_git=False),
              "grid_v01c_sha": lambda: check_arm_shards(
                  [{**r, "code_sha256": {**hx["code_sha256"], "src/roadobs/method/grid_v01c.py": "0" * 64}} for r in (rx0, rx1)],
                  real_p, ids, check_git=False),
              "core_pin_swapped": lambda: check_arm_shards(
                  [rx0, rx1], {**real_p, "producer_sha256": {**real_p["producer_sha256"],
                                                             "src/roadobs/method/fusion.py": "0" * 64}}, ids, check_git=False),
              "arm_grid_on_synth": lambda: check_arm_shards([{**sh0, "cal_thresholds": gx}, {**sh1, "cal_thresholds": gx}],
                                                            syn, ids, check_git=False)}
        res_x = {k: caught(f) for k, f in mx.items()}
        info["devreal_loader_mutations"] = res_x
        checks["devreal_loader_mutations_caught"] = all(res_x.values())
        checks["devreal_loader_clean_passes"] = not caught(lambda: check_arm_shards([rx0, rx1], real_p, ids, check_git=False))
        # ---- ABAB latency JSON: format + recomputation from samples + sha pin (audit #35 obs. 2)
        real_ids = [it["image_id"] for it in manifest_items(real)]
        ld = _lat_doc(real_ids)
        got_lat = validate_latency(ld, real, real_ids)
        checks["latency_valid_recomputed"] = (set(got_lat) == set(LAT_ARMS_ALLOWED) and all(
            got_lat[a]["ratio_p50"] == ld["arms"][a]["ratio_p50"] for a in got_lat) and
            got_lat["voi_K41"]["ratio_p50"] > 1.0 > got_lat["voi_K18"]["ratio_p95"])

        def lmut(f: Any) -> dict[str, Any]:
            d = json.loads(json.dumps(ld))
            f(d)
            return d

        def _set(path: tuple[str, ...], v: Any) -> Any:
            def f(d: dict[str, Any]) -> None:
                for k in path[:-1]:
                    d = d[k]
                d[path[-1]] = v
            return f

        a0 = ld["arms"]["voi_K41"]
        lm = {"step": _set(("step",), "V-01c-2b-2"), "frames_199": _set(("protocol", "n_frames"), 199),
              "warmup_29": _set(("protocol", "n_warmup"), 29), "repeats_5": _set(("protocol", "n_repeats"), 5),
              "order_abba": _set(("protocol", "order"), "ABBA"), "no_sync": _set(("protocol", "cuda_synchronize"), False),
              "threads_4": _set(("protocol", "torch_num_threads"), 4),
              "omp_16": _set(("protocol", "env_threads", "OMP_NUM_THREADS"), "16"),
              "baseline_other": _set(("protocol", "baseline"), "uem_dd_z1_fp16"),
              "no_deploy_cpu": _set(("protocol", "deploy_cpu_included"), False),
              "manifest": _set(("manifest_sha256",), "0" * 64),
              "frames_order": _set(("frame_ids",), real_ids[1:201]),
              "dirty": _set(("worker_git_dirty",), True), "cpu_device": _set(("device",), "cpu"),
              "core_sha": _set(("code_sha256", "src/roadobs/method/arms.py"), "0" * 64),
              "band_missing": lambda d: d["arms"].pop("band"),
              "unknown_arm": _set(("arms", "sahi"), a0),
              "ratio_edited": _set(("arms", "voi_K41", "ratio_p50"), a0["ratio_p50"] * 0.9),
              "p95_edited": _set(("arms", "voi_K18", "p95_b_ms"), ld["arms"]["voi_K18"]["p95_b_ms"] - 1.0),
              "samples_199": _set(("arms", "voi_K41", "samples_b_ms"), a0["samples_b_ms"][:199]),
              "sample_nan": _set(("arms", "band", "samples_a_ms"), [math.nan] + ld["arms"]["band"]["samples_a_ms"][1:]),
              "sample_neg": _set(("arms", "band", "samples_b_ms"), [-1.0] + ld["arms"]["band"]["samples_b_ms"][1:])}
        res_l = {k: caught(lambda f=f: validate_latency(lmut(f), real, real_ids)) for k, f in lm.items()}
        info["latency_mutations"] = res_l
        checks["latency_mutations_caught"] = all(res_l.values())
        lp = tdp / "abab.json"
        lp.write_text(json.dumps(ld), encoding="utf-8")
        lsha = sha256_file(lp)
        lat_ok, lat_sha = load_latency(str(lp), {**real, "latency_sha256": lsha}, real_ids)
        checks["latency_pin"] = (caught(lambda: load_latency(str(lp), {**real, "latency_sha256": None}, real_ids)) and
                                 caught(lambda: load_latency(str(lp), {**real, "latency_sha256": "0" * 64}, real_ids)) and
                                 caught(lambda: load_latency(str(lp), real, real_ids)) and   # real pin != this file
                                 caught(lambda: load_latency(str(lp), syn, real_ids)) and lat_sha == lsha and
                                 lat_ok == got_lat and load_latency(None, real, real_ids) == (None, None))
        # the pinned ABAB JSON (pin-only commit after the job): sha = pin and accepted by the format (timing keys only)
        try:
            lat_real, lat_real_sha = load_latency(DEVREAL_LATENCY_PATH, real, real_ids)
        except SystemExit as e:
            lat_real, lat_real_sha = None, None
            info["devreal_latency_refused"] = str(e)[:200]
        checks["devreal_latency_pin_eq_file"] = (lat_real_sha is not None and lat_real_sha == real["latency_sha256"] ==
                                                 sha256_file(WS / DEVREAL_LATENCY_PATH) and
                                                 set(LAT_ARMS_REQUIRED) <= set(lat_real or {}))
        # ---- Forge upload end to end (ForgeRun disabled, no network) + guards
        out = {"role": "informative", "script_sha256": "s" * 64, "inputs": {"x": 1}, "n_manifest": n_f, **rA}
        op = tdp / "out.json"
        op.write_text(json.dumps(out, allow_nan=True, default=float), encoding="utf-8")
        pv_ok = Provenance(git_sha="0" * 40, git_dirty=False, ckpt_sha256="none", manifest_sha256=syn["manifest_sha256"],
                           eval_sha="e" * 64, hashes_verified=True)
        rows = per_image_rows(base, _assign(maps), rA["operating_points"], 0)

        def up(pv: Any) -> str:
            try:
                forge_upload(out, op, pv, split="dev-synth", agent="claude", mode="disabled", per_image=rows,
                             run_dir=tdp / "wb")
                return "ok"
            except ContractError as e:
                info.setdefault("contract_errors", []).append(str(e)[:200])
                return "contract"
            except SystemExit:
                return "guard"

        checks["forge_upload_end_to_end"] = up(pv_ok) == "ok"
        checks["forge_dirty_refused"] = up(dataclasses.replace(pv_ok, git_dirty=True)) == "guard"
        checks["forge_manifest_refused"] = up(dataclasses.replace(pv_ok, manifest_sha256="0" * 64)) == "guard"
    checks = {k: bool(v) for k, v in checks.items()}
    allok = all(checks.values())
    print(json.dumps({"ok": allok, "n_checks": len(checks), "n_pass": sum(checks.values()), "checks": checks,
                      "info": info, "seconds": round(time.time() - t0, 1)}, indent=1, default=str))
    return 0 if allok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("self-test").set_defaults(fn=cmd_self_test)
    r = sub.add_parser("run")
    r.add_argument("--split", required=True, choices=tuple(SPLITS))
    r.add_argument("--latency", default=None, help="sha-pinned ABAB JSON of V-01c-2b-3 (format: validate_latency)")
    r.add_argument("--mode", default="online", choices=("online", "offline", "disabled"),
                   help="the decisive split (dev-real) accepts only 'online'")
    r.add_argument("--agent", default="claude")
    r.set_defaults(fn=cmd_run)
    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
