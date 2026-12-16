#!/usr/bin/env python3
"""METHOD H-g2 analysis (PREREG §D2a, F1 / recall branch): rule D-g2 of ``coord/DECISIONS.md`` AMD-METHOD-G-02 as
amended by AMD-METHOD-G-03 (candidate family ``{tau5_z, tau5} x {dF1, dRec}``, Holm, audit iter #24). CPU only.

Committed BEFORE any statistic of a calibrated arm is computed (R3). A separate file (audit iter #24, op. 2) so that
the producer ``scripts/method_g_f1.py`` (sha pinned in both shard headers) stays bit-identical on disk.

Subcommands
-----------
``run``        reads the two sha-pinned H-g2 shards, checks provenance (both workers clean, identical
               ``code_sha256`` / thetas / grid / plan / manifest, code-free git diff between the two worker commits),
               R1' (reported), then the D-g2 statistics and verdict; writes ``results/method/g2f1/METHOD-H-g2-analysis
               .json`` and logs it to Forge (stage ``debug``, clean tree enforced here).
``self-test``  synthetic frames through the real ``make_record`` (official instancer / segment metrics): vectorised
               F1 / recall == official ``aggregate_segments`` / ``recall_by_area`` at every grid threshold; ``t_eq``
               == brute force; fixed bootstrap with unit weights == point estimate; Holm; verdict truth table;
               positive control (row-dependent offset that lifts far small obstacles) => ``PASS_synth``; negative
               controls (monotone shift; reversed offset) => ``FAIL``; grid-edge controls => ``GRID_EDGE``; shard
               provenance mutations are caught; determinism.

Definitions (AMD-METHOD-G-02 / -03)
-----------------------------------
* ``cap`` = sum_f sum_k fp_k(raw llr, t*) of this run (11 sIoU thresholds).
* ``t_eq(arm)`` = smallest grid threshold whose suffix keeps ``fp_sum <= cap`` (``d1_analysis.t_eq_index``).
  ``t_eq`` at the lowest grid value (-2) or no feasible threshold => ``GRID_EDGE`` (no verdict).
* ``f1_mean``: official mean over the 11 sIoU thresholds of ``2TP / (2TP + FN + FP)`` (dataset sums).
  ``recall_small``: mean over GT components with 50 <= area < 1024 px of the official hit fraction
  (fraction of the 11 sIoU thresholds at which the component is a TP), both bins pooled.
* Paired sequence-block bootstrap (blocks = ``seq_id`` in manifest order, 2000, seed 0, ``d1_analysis
  .block_weights``), thresholds fixed on the full run (primary); ``reselect`` informative.
* One-sided bootstrap p = P*(delta* <= 0). Holm over the 4 hypotheses ``{tau5_z, tau5} x {dF1, dRec}``.
* ``PASS_synth`` <=> no ``GRID_EDGE`` on ``affine_z`` / ``tau5_z`` / ``tau5`` at ``cap`` AND some (arm, stat) has
  ``delta >= min_effect`` (dF1 0.02, dRec 0.05) AND ``p_holm < 0.025`` AND the fixed CI95 lower bound > 0.
  Adopted arm if PASS: the one passing more statistics; tie => ``tau5`` (the H-g1 candidate, fixed a priori).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

import numpy as np  # noqa: E402

from roadobs import d1_analysis as DA  # noqa: E402

HYP = "H-g2"
OUT_JSON = Path("results/method/g2f1/METHOD-H-g2-analysis.json")
SHARD_SHA256 = {0: "2d5ce29e2ebf25c056d9f515fe997c16aca38ec9a4a5a74b29f143f64f28d9e4",
                1: "19847890aa27fa9d635ccc8bd416f69e375686215ccef783f46069822517fa67"}
PRODUCER_SHA256 = {"scripts/method_g_f1.py": "fa8064a92536bbcac446ec06a47dd04fb5987f602b45dfdbcb3b9b5d98bc0e65",
                   "src/roadobs/method/g_maps.py": "6d75c98a3266374cdc47185f33ebbfbd5bf5bc4fc3dcc0e83cc7eb294168e994"}
REF = "affine_z"
FAMILY_ARMS: tuple[str, ...] = ("tau5_z", "tau5")
STATS: tuple[str, ...] = ("f1_mean", "recall_small")
MIN_EFFECT = {"f1_mean": 0.02, "recall_small": 0.05}
ALPHA_ONE_SIDED = 0.025
TIE_BREAK_ARM = "tau5"
CAP_MULTS_INFO = (0.5, 2.0)
N_SEQ_EXPECTED, N_SMALL_EXPECTED, N_FRAMES_EXPECTED = 219, 724, 484
CODE_DIRS = ("src/", "scripts/", "eval/", "manifests/", "configs/", "third_party/")


def _sw() -> Any:
    import smiyc_wrapper as sw

    return sw


# --------------------------------------------------------------------------------------------------- tables
def comp_table(recs: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    sizes, frame = [], []
    for f, r in enumerate(recs):
        for a in r["size_gt"]:
            sizes.append(int(a))
            frame.append(f)
    return np.asarray(sizes, dtype=np.int64), np.asarray(frame, dtype=np.int64)


def arm_table(recs: Sequence[Mapping[str, Any]], n_thr: int) -> dict[str, np.ndarray]:
    """tp / fn / fp [n_f, n_thr, 11], per-frame fp sums [n_f, n_thr], sIoU / hit fraction [n_comp, n_thr]."""
    thr = np.asarray(_sw().THRESH_SIOU, dtype=np.float64)
    n_f, n_k = len(recs), len(thr)
    tp, fn, fp = (np.zeros((n_f, n_thr, n_k), dtype=np.int64) for _ in range(3))
    rows = []
    for f, r in enumerate(recs):
        if len(r["seg"]) != n_thr:
            raise AssertionError(f"{r['image_id']}: {len(r['seg'])} seg entries != {n_thr}")
        for i, s in enumerate(r["seg"]):
            if len(s["sIoU_gt"]) != len(r["size_gt"]):
                raise AssertionError(f"{r['image_id']}: sIoU_gt / size_gt length mismatch")
            tp[f, i], fn[f, i], fp[f, i] = s["tp"], s["fn"], s["fp"]
        rows.append(np.asarray([s["sIoU_gt"] for s in r["seg"]], dtype=np.float64).reshape(n_thr, -1).T)
    siou = np.concatenate(rows, axis=0) if rows else np.zeros((0, n_thr))
    hit = (siou[:, :, None] >= thr[None, None, :]).mean(axis=2)
    return {"tp": tp, "fn": fn, "fp": fp, "fp_frame": fp.sum(axis=2), "siou": siou, "hit_frac": hit}


def f1_from_sums(tp: np.ndarray, fn: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Official mean F1 over the last axis (11 sIoU thresholds); NaN if any denominator is 0 (official)."""
    den = 2 * tp + fn + fp
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), np.nan)
    return f1.mean(axis=-1)


def f1_w(w: np.ndarray, tab: Mapping[str, np.ndarray], i: int) -> np.ndarray:
    return f1_from_sums(w @ tab["tp"][:, i, :], w @ tab["fn"][:, i, :], w @ tab["fp"][:, i, :])


def recall_w(wc: np.ndarray, mask: np.ndarray, hit_col: np.ndarray) -> np.ndarray:
    num = wc[:, mask] @ hit_col[mask]
    den = wc[:, mask].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def operating_point(fp_tot: np.ndarray, cap: float) -> tuple[int | None, str]:
    i = DA.t_eq_index(fp_tot, list(range(len(fp_tot))), cap)
    if i is None:
        return None, "INFEASIBLE"
    return i, ("LOWER_EDGE" if i == 0 else "OK")


def point_stats(tab: Mapping[str, np.ndarray], i: int, comps: Mapping[str, Any], n_f: int) -> dict[str, Any]:
    one = np.ones((1, n_f))
    onec = one[:, comps["frame"]]
    out = {"f1_mean": float(f1_w(one, tab, i)[0]),
           "recall_small": float(recall_w(onec, comps["small"], tab["hit_frac"][:, i])[0]),
           "DR_small": float(np.mean(tab["siou"][comps["small"], i] >= DA.DETECT_SIOU)),
           "fp_sum": int(tab["fp_frame"][:, i].sum()), "fp_per_frame": float(tab["fp_frame"][:, i].sum()) / 11 / n_f}
    for b in comps["bin_names"]:
        m = comps["bins"] == b
        out[f"recall_bin_{b}"] = float(recall_w(onec, m, tab["hit_frac"][:, i])[0]) if m.any() else math.nan
    return out


def official_check(recs: Sequence[Mapping[str, Any]], i: int, ps: Mapping[str, Any]) -> float:
    """Max |vectorised - official| for f1_mean, fp_per_frame and the pooled small recall (must be ~0)."""
    from roadobs.frame_records import segment_metrics_at

    o = segment_metrics_at(recs, i)
    n1, n2 = o["n_comp_bin_50_256"], o["n_comp_bin_256_1024"]
    r_small = (o["recall_bin_50_256"] * n1 + o["recall_bin_256_1024"] * n2) / (n1 + n2) if n1 + n2 else math.nan
    pairs = [(o["f1_mean"], ps["f1_mean"]), (o["fp_per_frame"], ps["fp_per_frame"]), (r_small, ps["recall_small"])]
    d = 0.0
    for a, b in pairs:
        if math.isnan(a) and math.isnan(b):
            continue
        d = max(d, abs(a - b)) if not (math.isnan(a) or math.isnan(b)) else math.inf
    return d


def holm(pvals: Mapping[str, float]) -> dict[str, float]:
    keys = sorted(pvals, key=lambda k: (pvals[k], k))
    m = len(keys)
    out: dict[str, float] = {}
    run = 0.0
    for j, k in enumerate(keys):
        run = max(run, min(1.0, (m - j) * pvals[k]))
        out[k] = run
    return out


def decide(edge: Mapping[str, str], tests: Mapping[str, Mapping[str, Any]], family: Sequence[str] = FAMILY_ARMS,
           tie: str = TIE_BREAK_ARM) -> dict[str, Any]:
    """D-g2 (AMD-METHOD-G-03). ``edge``: arm -> operating-point status at cap; ``tests``: 'arm|stat' -> delta,
    ci95_lo, p_holm."""
    blocked = sorted(a for a, s in edge.items() if s != "OK")
    passing = {k: bool(t["delta"] >= MIN_EFFECT[k.split("|")[1]] and t["p_holm"] < ALPHA_ONE_SIDED and
                       t["ci95_lo"] > 0) for k, t in tests.items()}
    if blocked:
        return {"verdict": "GRID_EDGE", "blocked_arms": blocked, "passing": passing, "adopted_arm": None}
    n_pass = {a: sum(v for k, v in passing.items() if k.split("|")[0] == a) for a in family}
    best = max(n_pass.values())
    if best == 0:
        return {"verdict": "FAIL", "blocked_arms": [], "passing": passing, "adopted_arm": None}
    winners = [a for a in family if n_pass[a] == best]
    adopted = winners[0] if len(winners) == 1 else tie
    return {"verdict": "PASS_synth", "blocked_arms": [], "passing": passing, "adopted_arm": adopted}


# --------------------------------------------------------------------------------------------------- core
def analyze_core(records: Sequence[Mapping[str, Any]], grid: Sequence[float], ref: str, family: Sequence[str],
                 tie: str, n_boot: int = DA.N_BOOT, seed: int = DA.SEED, check_official: bool = True
                 ) -> dict[str, Any]:
    sw = _sw()
    grid = [float(g) for g in grid]
    if any(b <= a for a, b in zip(grid, grid[1:])):
        raise ValueError("grid must be strictly increasing")
    n_f, n_thr = len(records), len(grid)
    arms = [ref, *family]
    raw_recs = [r["raw"] for r in records]
    arm_recs = {m: [r["arms"][m] for r in records] for m in arms}
    sizes, cframe = comp_table(raw_recs)
    for m in arms:
        s2, f2 = comp_table(arm_recs[m])
        if not (np.array_equal(s2, sizes) and np.array_equal(f2, cframe)):
            raise AssertionError(f"arm {m}: GT components differ from the raw record")
    bin_names = [b for b, _, _ in sw.AREA_BINS]
    bins = np.asarray([sw.area_bin(float(a)) for a in sizes]) if len(sizes) else np.asarray([], dtype=str)
    comps = {"frame": cframe, "bins": bins, "bin_names": bin_names, "small": np.isin(bins, DA.SMALL_BINS)}
    seq_ids = [r["seq_id"] for r in records]
    raw_tab = arm_table(raw_recs, 1)
    tabs = {m: arm_table(arm_recs[m], n_thr) for m in arms}
    cap = int(raw_tab["fp_frame"][:, 0].sum())
    out: dict[str, Any] = {
        "n_frames": n_f, "n_components": int(len(sizes)), "n_small": int(comps["small"].sum()),
        "n_per_bin": {b: int((bins == b).sum()) for b in bin_names}, "n_sequences": len(dict.fromkeys(seq_ids)),
        "grid": [grid[0], grid[-1], len(grid)], "cap": cap, "cap_fp_per_frame": cap / 11 / n_f,
        "raw_at_t_star": point_stats(raw_tab, 0, comps, n_f), "ref": ref, "family_arms": list(family),
    }
    max_dev = 0.0
    if check_official:
        max_dev = max(max_dev, official_check(raw_recs, 0, out["raw_at_t_star"]))
    ops: dict[str, dict[str, Any]] = {}
    for mult in (1.0, *CAP_MULTS_INFO):
        key = f"cap_x{mult:g}"
        ops[key] = {}
        for m in arms:
            i, st = operating_point(tabs[m]["fp_frame"].sum(axis=0), mult * cap)
            e: dict[str, Any] = {"status": st, "t_eq_index": i, "t_eq": None if i is None else grid[i]}
            if i is not None:
                e |= point_stats(tabs[m], i, comps, n_f)
                e["fp_sum_minus_cap"] = e["fp_sum"] - mult * cap
                if check_official:
                    max_dev = max(max_dev, official_check(arm_recs[m], i, e))
            ops[key][m] = e
        for m in family:
            a, b = ops[key][ref], ops[key][m]
            ops[key][f"delta_{m}"] = {s: (b[s] - a[s]) if (a["t_eq_index"] is not None and b["t_eq_index"] is not None)
                                      else None for s in (*STATS, "DR_small", "fp_per_frame")}
    out["operating_points"] = ops
    out["official_max_abs_dev"] = max_dev
    if check_official and not max_dev <= 1e-12:
        raise AssertionError(f"vectorised statistics differ from the official ones by {max_dev}")
    # pixel AP (informative)
    from roadobs.frame_records import pixel_metrics

    out["pixel"] = {"raw": pixel_metrics(raw_recs), **{m: pixel_metrics(arm_recs[m]) for m in arms}}

    # ---- bootstrap (paired sequence blocks)
    w = DA.block_weights(seq_ids, n_boot, seed)
    wc = w[:, cframe]
    op1 = ops["cap_x1"]
    fixed: dict[str, Any] = {}
    reps: dict[str, dict[str, np.ndarray]] = {}
    for m in arms:
        i = op1[m]["t_eq_index"]
        if i is None:
            continue
        reps[m] = {"f1_mean": f1_w(w, tabs[m], i), "recall_small": recall_w(wc, comps["small"], tabs[m]["hit_frac"][:, i])}
        fixed[m] = {s: DA._ci(v) for s, v in reps[m].items()}
    tests: dict[str, dict[str, Any]] = {}
    for m in family:
        if m not in reps or ref not in reps:
            continue
        for s in STATS:
            d = reps[m][s] - reps[ref][s]
            c = DA._ci(d)
            fixed[f"delta_{m}|{s}"] = c
            tests[f"{m}|{s}"] = {"delta": op1[f"delta_{m}"][s], "ci95_lo": c["ci95"][0], "ci95_hi": c["ci95"][1],
                                 "p_one_sided": c.get("p_le_0", 1.0)}
    ph = holm({k: t["p_one_sided"] for k, t in tests.items()})
    for k in tests:
        tests[k]["p_holm"] = ph[k]
    # reselect (informative): t_eq re-chosen per replicate against the replicate's cap
    capb = w @ raw_tab["fp_frame"][:, 0]
    resel: dict[str, Any] = {}
    rr: dict[str, dict[str, np.ndarray]] = {}
    for m in arms:
        idx = DA.t_eq_index_batch(w @ tabs[m]["fp_frame"], list(range(n_thr)), capb)
        bad = idx <= 0                                     # infeasible (-1) or lower grid edge (0)
        ii = np.where(idx >= 0, idx, 0)
        tp = (w @ tabs[m]["tp"].reshape(n_f, -1)).reshape(n_boot, n_thr, -1)[np.arange(n_boot), ii]
        fn = (w @ tabs[m]["fn"].reshape(n_f, -1)).reshape(n_boot, n_thr, -1)[np.arange(n_boot), ii]
        fp = (w @ tabs[m]["fp"].reshape(n_f, -1)).reshape(n_boot, n_thr, -1)[np.arange(n_boot), ii]
        sm = comps["small"]
        num = (wc[:, sm] @ tabs[m]["hit_frac"][sm])[np.arange(n_boot), ii]
        den = wc[:, sm].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            rec = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        rr[m] = {"f1_mean": np.where(bad, np.nan, f1_from_sums(tp, fn, fp)), "recall_small": np.where(bad, np.nan, rec)}
        resel[m] = {"p_grid_edge": float(bad.mean()), **{s: DA._ci(v) for s, v in rr[m].items()}}
    for m in family:
        for s in STATS:
            resel[f"delta_{m}|{s}"] = DA._ci(rr[m][s] - rr[ref][s])
    out["bootstrap"] = {"n_boot": n_boot, "seed": seed, "fixed": fixed, "reselect_informative": resel}
    out["tests"] = tests
    out["decision"] = decide({m: op1[m]["status"] for m in arms}, tests, family, tie) | {
        "rule": "PASS_synth <=> no GRID_EDGE (ref + family at cap) AND exists (arm, stat) in {tau5_z, tau5} x "
                "{f1_mean, recall_small}: delta >= {0.02, 0.05} AND Holm(one-sided bootstrap p) < 0.025 AND fixed "
                "CI95 low > 0; adopted arm: most passing stats, tie -> tau5 (AMD-METHOD-G-03)"}
    return out


# --------------------------------------------------------------------------------------------------- real data
def load_merged() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import method_g_f1 as MG
    from roadobs.frame_records import read_shard, sha256_file

    shards = []
    for k, sha in SHARD_SHA256.items():
        p, _ = MG.shard_paths(k)
        if sha256_file(p) != sha:
            raise SystemExit(f"shard {k}: sha256 != pin")
        shards.append(read_shard(p))
    same = ("tag", "hyp", "z", "mode", "t_star", "raw_thresholds", "cal_thresholds", "arms", "ref", "cand", "zid",
            "manifest_sha256", "plan_sha256", "num_shards", "h_g1_json_sha256", "g_calib_sha256", "thetas",
            "code_sha256", "h_tau1c")
    prov = check_provenance(shards, same)
    if [s["shard_index"] for s in shards] != [0, 1]:
        raise SystemExit("shard indices")
    _raw, items = MG.D1.load_items(MG.MANIFEST)
    order = [it["image_id"] for it in items]
    by_id: dict[str, dict[str, Any]] = {}
    for s in shards:
        ids, _, _ = MG.plan_ids(int(s["shard_index"]))
        if [r["image_id"] for r in s["records"]] != ids or s["image_ids"] != ids:
            raise SystemExit(f"shard {s['shard_index']}: coverage differs from the pinned plan")
        for r in s["records"]:
            if r["image_id"] in by_id:
                raise SystemExit(f"{r['image_id']} in two shards")
            by_id[r["image_id"]] = r
    if sorted(by_id) != sorted(order) or len(order) != N_FRAMES_EXPECTED:
        raise SystemExit(f"n_evaluated {len(by_id)} != len(manifest) {len(order)}")
    recs = [by_id[i] for i in order]
    # R1' + integrity (reported; the verdict uses this self-consistent run)
    r1p = {}
    for s in shards:
        ids, _, _ = MG.plan_ids(int(s["shard_index"]))
        pinned, t_idx = MG.load_raw_pinned(set(ids))
        r1p[str(s["shard_index"])] = MG.check_shard(s, ids, pinned, t_idx)
    prov["checks_per_shard"] = r1p
    prov["R1p_ok"] = all(c["R1p"]["ok"] for c in r1p.values())
    prov["structure_ok"] = all(c["all_ok"] for c in r1p.values())
    if not prov["structure_ok"]:
        raise SystemExit("shard structure / integrity checks failed")
    if shards[0]["cal_thresholds"] != MG.GM.cal_grid() or shards[0]["ref"] != REF or \
            set(shards[0]["arms"]) != {REF, *FAMILY_ARMS}:
        raise SystemExit("grid / arms differ from AMD-METHOD-G-02")
    prov["grid"] = shards[0]["cal_thresholds"]
    prov["worker_git_sha"] = [s["worker_git_sha"] for s in shards]
    prov["vram_peak_alloc_gib"] = [s["vram_peak_alloc_gib"] for s in shards]
    return recs, prov


def check_provenance(shards: Sequence[Mapping[str, Any]], same: Sequence[str]) -> dict[str, Any]:
    """Audit iter #24 op. 3: clean workers, identical code / thetas / grid; producer sha = pin; code-free diff."""
    dirty = [s.get("shard_index") for s in shards if s.get("worker_git_dirty") is not False]
    if dirty:
        raise SystemExit(f"shards {dirty}: worker_git_dirty is not False")
    for k in same:
        if len({json.dumps(s.get(k), sort_keys=True) for s in shards}) != 1:
            raise SystemExit(f"shards disagree on {k!r}")
    for p, sha in PRODUCER_SHA256.items():
        if shards[0]["code_sha256"].get(p) != sha:
            raise SystemExit(f"producer {p}: header sha != pin")
    shas = sorted({s["worker_git_sha"] for s in shards})
    changed: list[str] = []
    if len(shas) > 1:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=WS, capture_output=True, text=True,
                             check=True).stdout.strip()
        pre = str(WS.relative_to(top)) + "/" if WS != Path(top) else ""
        for a, b in zip(shas, shas[1:]):
            changed += subprocess.run(["git", "diff", "--name-only", a, b], cwd=WS, capture_output=True, text=True,
                                      check=True).stdout.split()
        code = [c for c in changed if c.removeprefix(pre).startswith(CODE_DIRS)]
        if code:
            raise SystemExit(f"code changed between worker commits: {code}")
    return {"worker_git_shas": shas, "files_changed_between_workers": changed}


def cmd_run(args: argparse.Namespace) -> int:
    from roadobs.frame_records import sha256_file
    from roadobs.tracking import ForgeRun, collect_provenance, git_state

    t0 = time.time()
    git_sha, dirty = git_state(WS)
    if dirty and args.mode != "disabled":
        raise SystemExit("run requires a clean git tree (the analysis code must be committed first: R3)")
    recs, prov = load_merged()
    print(json.dumps({"R1p_ok": prov["R1p_ok"], "structure_ok": prov["structure_ok"],
                      "worker_git_shas": prov["worker_git_shas"]}), flush=True)
    res = analyze_core(recs, prov["grid"], REF, FAMILY_ARMS, TIE_BREAK_ARM)
    res["sanity"] = {"n_sequences_ok": res["n_sequences"] == N_SEQ_EXPECTED,
                     "n_small_ok": res["n_small"] == N_SMALL_EXPECTED}
    script_sha = sha256_file(Path(__file__).resolve())
    out = {"hypothesis": HYP, "git_sha": git_sha, "git_dirty": dirty, "script_sha256": script_sha,
           "shard_sha256": SHARD_SHA256, "producer_sha256": PRODUCER_SHA256,
           "d1_analysis_sha256": sha256_file(WS / "src/roadobs/d1_analysis.py"),
           "provenance": {k: v for k, v in prov.items() if k != "grid"}, **res,
           "seconds": round(time.time() - t0, 1)}
    p = WS / OUT_JSON
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n", encoding="utf-8")
    dec = res["decision"]
    print(json.dumps({"decision": dec, "tests": res["tests"], "cap": res["cap"],
                      "op_cap_x1": {m: {k: v for k, v in e.items() if k in ("status", "t_eq", "f1_mean",
                                                                                "recall_small", "fp_sum")}
                                    for m, e in res["operating_points"]["cap_x1"].items() if not m.startswith("delta")},
                      "out_sha256": sha256_file(p)}, indent=1, default=float), flush=True)
    if args.mode == "disabled":
        return 0
    op1 = res["operating_points"]["cap_x1"]
    metrics: dict[str, Any] = {"cap": float(res["cap"]), "R1p_ok": float(prov["R1p_ok"]),
                               "pass": float(dec["verdict"] == "PASS_synth"),
                               "grid_edge": float(dec["verdict"] == "GRID_EDGE"), "seconds": out["seconds"],
                               "raw_f1_mean": res["raw_at_t_star"]["f1_mean"],
                               "raw_recall_small": res["raw_at_t_star"]["recall_small"]}
    for m in (REF, *FAMILY_ARMS):
        for k in ("t_eq", "f1_mean", "recall_small", "DR_small", "fp_per_frame"):
            v = op1[m].get(k)
            metrics[f"{m}_{k}"] = math.nan if v is None else float(v)
    for k, t in res["tests"].items():
        kk = k.replace("|", "_")
        metrics |= {f"d_{kk}": float(t["delta"]), f"d_{kk}_ci95_lo": float(t["ci95_lo"]),
                    f"d_{kk}_ci95_hi": float(t["ci95_hi"]), f"d_{kk}_p_holm": float(t["p_holm"])}
    per_image = []
    for f, r in enumerate(recs):
        row = {"image_id": r["image_id"], "seq_id": r["seq_id"], "city": r["city"], "v_h_source": r["v_h_source"]}
        for m in (REF, *FAMILY_ARMS):
            i = op1[m]["t_eq_index"]
            row[f"fp_{m}"] = None if i is None else int(sum(r["arms"][m]["seg"][i]["fp"]))
        per_image.append(row)
    with ForgeRun(stage="debug", task_id=f"METHOD-{HYP}-analysis", agent=args.agent, split="DEV-synth-v1",
                  prereg_id="METHOD", provenance=collect_provenance(manifest_path=WS / "manifests/dev_synth_v1.json"),
                  mode=args.mode, tags=("method:g", f"hyp:{HYP}", f"verdict:{dec['verdict']}", "amd:G-03"),
                  config={"hypothesis": HYP, "kind": "D-g2-analysis", "script_sha256": script_sha,
                          "shard_sha256": SHARD_SHA256, "rule": dec["rule"], "verdict": dec["verdict"],
                          "adopted_arm": dec["adopted_arm"]}) as run:
        run.log_artifact_file(p, name=f"METHOD-{HYP}-analysis", artifact_type="diagnostic")
        run.finalize(n_evaluated=len(recs), n_manifest=N_FRAMES_EXPECTED, metrics=metrics, per_image=per_image,
                     allow_nan_keys=[k for k, v in metrics.items() if isinstance(v, float) and math.isnan(v)])
        print(f"[{HYP}] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
    return 0


# --------------------------------------------------------------------------------------------------- self-test
H, W = 96, 160
VOID_ROWS = 12


def _synth_frame(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Label {0,1,255} + raw llr: far (upper) small obstacles are weak, near ones strong, FP blobs low in the image."""
    lbl = np.zeros((H, W), dtype=np.int64)
    lbl[:VOID_ROWS] = 255
    s = -10.0 + np.kron(rng.normal(0, 0.8, (H // 8, W // 8)), np.ones((8, 8))) + rng.normal(0, 0.05, (H, W))
    for _ in range(3):                                       # far small obstacles (64-196 px): raw score below t*
        e = int(rng.integers(8, 15))
        r0, c0 = int(rng.integers(VOID_ROWS + 2, 40 - e)), int(rng.integers(2, W - e - 2))
        lbl[r0:r0 + e, c0:c0 + e] = 1
        s[r0:r0 + e, c0:c0 + e] = -5.2 + rng.normal(0, 0.1, (e, e))
    e = int(rng.integers(10, 20))                            # one near small obstacle: strong
    r0, c0 = int(rng.integers(50, H - e - 2)), int(rng.integers(2, W - e - 2))
    lbl[r0:r0 + e, c0:c0 + e] = 1
    s[r0:r0 + e, c0:c0 + e] = 1.0 + rng.normal(0, 0.1, (e, e))
    if rng.random() < 0.5:                                   # a large obstacle (1024-4096 px)
        r0, c0 = 44, int(rng.integers(2, W - 42))
        lbl[r0:r0 + 36, c0:c0 + 36] = np.where(lbl[r0:r0 + 36, c0:c0 + 36] == 0, 1, lbl[r0:r0 + 36, c0:c0 + 36])
        s[r0:r0 + 36, c0:c0 + 36] = 2.0
    for _ in range(int(rng.integers(1, 4))):                 # FP blobs on road, low in the image
        r0, c0 = int(rng.integers(62, H - 12)), int(rng.integers(2, W - 12))
        if (lbl[r0:r0 + 10, c0:c0 + 10] == 0).all():
            s[r0:r0 + 10, c0:c0 + 10] = -3.5
    s[lbl == 255] = -12.0
    return lbl, s.astype(np.float32)


def _synth_records(n_seq: int, per_seq: int, seed: int, t_star: float) -> tuple[list[dict[str, Any]], list[float]]:
    from roadobs.frame_records import make_record
    from roadobs.method import g_maps as GM

    grid = GM.cal_grid()
    rng = np.random.default_rng(seed)
    rows = np.arange(H, dtype=np.float64)[:, None]
    bump = np.clip((40.0 - rows) / 28.0, -1.0, 1.0)           # +1 far rows .. -1 near rows
    recs = []
    for q in range(n_seq):
        for j in range(per_seq):
            lbl, s = _synth_frame(rng)
            iid, sid = f"synth_{q:03d}_{j}", f"seq_{q:03d}"
            ref = 0.67 * s.astype(np.float64) + 3.94
            maps = {"ref": ref, "pos": ref + 1.6 * bump, "zero": ref + 0.5, "rev": ref - 1.6 * bump,
                    "lo": ref - 30.0}
            arms = {m: make_record(c, lbl, grid, image_id=iid, seq_id=sid, exact_ap=False) for m, c in maps.items()}
            raw = make_record(s, lbl, [t_star], image_id=iid, seq_id=sid)
            recs.append({"image_id": iid, "seq_id": sid, "raw": raw, "arms": arms})
    return recs, grid


def cmd_self_test(_args: argparse.Namespace) -> int:
    t0 = time.time()
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    # pure functions
    rng = np.random.default_rng(1)
    ok = True
    for _ in range(300):
        fp = rng.integers(0, 30, size=12)
        cap = int(rng.integers(0, 30))
        i, st = operating_point(fp, cap)
        brute = [j for j in range(12) if all(fp[k] <= cap for k in range(j, 12))]
        exp = None if not brute else brute[0]
        ok &= (i == exp) and (st == ("INFEASIBLE" if exp is None else "LOWER_EDGE" if exp == 0 else "OK"))
    checks["t_eq_brute_force"] = ok
    ph = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.0})
    checks["holm"] = ph == {"d": 0.0, "a": 0.03, "c": 0.06, "b": 0.06}
    t_ok = {"delta": 0.06, "ci95_lo": 0.01, "p_holm": 0.001}
    t_small = {"delta": 0.015, "ci95_lo": 0.01, "p_holm": 0.001}   # below both minimum effects
    t_ns = {"delta": 0.06, "ci95_lo": 0.01, "p_holm": 0.03}
    ok_edge = {"affine_z": "OK", "tau5_z": "OK", "tau5": "OK"}
    tt = {f"{a}|{s}": t_small for a in ("tau5_z", "tau5") for s in STATS}
    checks["verdict_fail_small_effect"] = decide(ok_edge, tt)["verdict"] == "FAIL"
    checks["verdict_fail_holm"] = decide(ok_edge, tt | {"tau5_z|recall_small": t_ns})["verdict"] == "FAIL"
    d1 = decide(ok_edge, tt | {"tau5_z|recall_small": t_ok})
    checks["verdict_default_family"] = decide.__defaults__ == (("tau5_z", "tau5"), "tau5")
    checks["verdict_pass_rec_tau5_z"] = d1["verdict"] == "PASS_synth" and d1["adopted_arm"] == "tau5_z"
    d2 = decide(ok_edge, tt | {"tau5_z|recall_small": t_ok, "tau5|f1_mean": {**t_ok, "delta": 0.021}})
    checks["verdict_tie_to_tau5"] = d2["verdict"] == "PASS_synth" and d2["adopted_arm"] == "tau5"
    checks["verdict_edge_blocks"] = decide({**ok_edge, "tau5": "LOWER_EDGE"},
                                           tt | {"tau5_z|recall_small": t_ok})["verdict"] == "GRID_EDGE"
    checks["verdict_nan_fails"] = decide(ok_edge, tt | {"tau5|f1_mean": {"delta": math.nan, "ci95_lo": math.nan,
                                                                          "p_holm": 1.0}})["verdict"] == "FAIL"
    # synthetic records through the official instancer / segment metrics
    t_star = -4.5
    recs, grid = _synth_records(24, 2, seed=7, t_star=t_star)
    n_f = len(recs)
    sizes, cframe = comp_table([r["raw"] for r in recs])
    sw = _sw()
    bins = np.asarray([sw.area_bin(float(a)) for a in sizes])
    comps = {"frame": cframe, "bins": bins, "bin_names": [b for b, _, _ in sw.AREA_BINS],
             "small": np.isin(bins, DA.SMALL_BINS)}
    info["n_components"], info["n_small"] = int(len(sizes)), int(comps["small"].sum())
    dev = 0.0
    for m in ("ref", "pos"):
        tab = arm_table([r["arms"][m] for r in recs], len(grid))
        for i in range(len(grid)):
            dev = max(dev, official_check([r["arms"][m] for r in recs], i, point_stats(tab, i, comps, n_f)))
    checks["vectorised_eq_official_all_thresholds"] = dev <= 1e-12
    info["official_max_abs_dev"] = dev
    tab = arm_table([r["arms"]["ref"] for r in recs], len(grid))
    one = np.ones((1, n_f))
    w2 = np.vstack([one, 2 * one])
    checks["f1_scale_invariant_weights"] = abs(float(f1_w(w2, tab, 20)[1] - f1_w(w2, tab, 20)[0])) < 1e-12
    checks["dr_small_counts"] = point_stats(tab, 20, comps, n_f)["DR_small"] == float(
        np.mean(tab["siou"][comps["small"], 20] >= 0.5))
    # controls: positive / negatives / grid edge
    if True:
        r_pos = analyze_core(recs, grid, "ref", ("pos", "zero"), "pos", n_boot=400)
        info["pos"] = {"tests": r_pos["tests"], "decision": r_pos["decision"]["verdict"],
                       "status": {m: r_pos["operating_points"]["cap_x1"][m]["status"] for m in ("ref", "pos", "zero")}}
        checks["positive_control_pass"] = r_pos["decision"]["verdict"] == "PASS_synth" and \
            r_pos["decision"]["adopted_arm"] == "pos"
        checks["zero_shift_not_passing"] = not any(v for k, v in r_pos["decision"]["passing"].items()
                                                   if k.startswith("zero|"))
        checks["fp_at_t_eq_le_cap"] = all(r_pos["operating_points"]["cap_x1"][m]["fp_sum"] <= r_pos["cap"]
                                          for m in ("ref", "pos", "zero"))
        r_neg = analyze_core(recs, grid, "ref", ("rev", "zero"), "rev", n_boot=400)
        checks["negative_controls_fail"] = r_neg["decision"]["verdict"] == "FAIL"
        info["neg"] = {"tests": r_neg["tests"], "decision": r_neg["decision"]["verdict"]}
        r_edge = analyze_core(recs, grid, "ref", ("pos", "lo"), "pos", n_boot=200, check_official=False)
        checks["grid_edge_control"] = r_edge["decision"]["verdict"] == "GRID_EDGE" and \
            r_edge["decision"]["blocked_arms"] == ["lo"]
        # fixed bootstrap with unit weights == point estimate (replicate rows of ones)
        i_ref = r_pos["operating_points"]["cap_x1"]["ref"]["t_eq_index"]
        tab_ref = arm_table([r["arms"]["ref"] for r in recs], len(grid))
        checks["unit_weight_bootstrap_eq_point"] = abs(float(f1_w(one, tab_ref, i_ref)[0]) -
                                                       r_pos["operating_points"]["cap_x1"]["ref"]["f1_mean"]) < 1e-15
        # determinism
        r_pos2 = analyze_core(recs, grid, "ref", ("pos", "zero"), "pos", n_boot=400, check_official=False)
        checks["deterministic"] = json.dumps(r_pos2["tests"], sort_keys=True) == json.dumps(r_pos["tests"],
                                                                                         sort_keys=True)
    # provenance mutations
    base = {"shard_index": 0, "worker_git_dirty": False, "worker_git_sha": "x", "code_sha256": dict(PRODUCER_SHA256),
            "thetas": {"a": [1.0]}, "cal_thresholds": grid}

    def caught(shards: list[dict[str, Any]]) -> bool:
        try:
            check_provenance(shards, ("code_sha256", "thetas", "cal_thresholds"))
        except SystemExit:
            return True
        return False

    checks["prov_clean_passes"] = not caught([base, {**base, "shard_index": 1}])
    checks["prov_dirty_caught"] = caught([base, {**base, "shard_index": 1, "worker_git_dirty": True}])
    checks["prov_code_sha_caught"] = caught([base, {**base, "shard_index": 1,
                                                    "code_sha256": {**PRODUCER_SHA256, "x.py": "0"}}])
    checks["prov_producer_pin_caught"] = caught([{**base, "code_sha256": {"scripts/method_g_f1.py": "0"}}] * 2)
    checks["prov_theta_caught"] = caught([base, {**base, "shard_index": 1, "thetas": {"a": [1.5]}}])
    real_diff = check_provenance([{**base, "worker_git_sha": "cc09eeb374d4f6cf3fa2a4c98356d8a05f1b529b"},
                                  {**base, "worker_git_sha": "848e73a1ea1f6c50fe4967f5ed42e6b739ba72e6"}],
                                 ("code_sha256",))
    checks["prov_real_worker_diff_code_free"] = len(real_diff["files_changed_between_workers"]) == 4
    checks["prov_code_diff_caught"] = caught([{**base, "worker_git_sha": "4993c99"},
                                              {**base, "worker_git_sha": "cc09eeb374d4f6cf3fa2a4c98356d8a05f1b529b"}])
    checks = {k: bool(v) for k, v in checks.items()}
    allok = all(checks.values())
    print(json.dumps({"ok": allok, "n_checks": len(checks), "n_pass": sum(checks.values()), "checks": checks,
                      "info": info, "seconds": round(time.time() - t0, 1)}, indent=1, default=float))
    return 0 if allok else 1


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
