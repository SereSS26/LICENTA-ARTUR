#!/usr/bin/env python3
"""G2 / D2b: cross-scale drift of the inlier (road) pixel FPR at a common threshold, from stored D1 records.

PREREG §D2b: "the ratio of inlier road-pixel FPR at a common threshold across z in {0.5, 1, 2} > 2x makes the
calibration g(s, tau) mandatory; <= 1.25x allows simple fusion by replacement." This script fixes the parts PREREG
leaves open. They were written down and committed BEFORE this script was run on real data (see the git history):

* **Scales.** ``z = 2`` (D1 tag ``z2-roi``), ``z = 1`` (``z1-roi``, D0-parity checked) and ``z_low = 519/1024``
  (tag ``z0p506836-roi``) for "0.5": LaF frames are 1024x2048, the upstream UEM sliding window is 518x1036 and
  refuses ``h < 518``, while ``h = 518`` gives zero windows (upstream loop, ``check_window_geometry``). 519/1024 is
  the smallest zoom >= 0.5 the frozen pipeline runs unchanged (4 windows, h x w = 519 x 1038). Amendment
  AMD-PREREG-D2-01 in ``coord/DECISIONS.md``.
* **Common threshold (primary).** ``t*`` = D0 best pixel-F1 threshold (hash-pinned, -4.508), i.e. the operating
  threshold a replacement fusion would apply to every scale. Secondary (no verdict): every stored grid threshold.
* **Inlier pixels.** ``label == 0`` inside the evaluated ROI (``label < 255``); identical across scales (checked).
* **Statistic.** ``FPR(z, t) = sum_f FP_f(z, t) / sum_f N_neg_f`` with ``FP_f = #{road pixels: fp16 score >= t}``
  (pooled over the 229 frames). ``drift(t) = max_{a, b} FPR(a, t) / FPR(b, t)`` over the three scales.
* **Exactness.** Records keep the official per-frame percentile histogram (``bc``: >= 384 negative-quantile bins),
  not the score maps (AGENTS.md §1.3), so ``FP_f(t)`` is known up to the one bin straddling ``t``:
  ``lo = bins entirely >= t``, ``hi = bins with upper edge > t`` (exact bounds, self-tested against a direct
  count). Pooled bounds give ``drift in [max lo_a / hi_b, max hi_a / lo_b]``. A uniform-within-bin
  interpolation (``mid``) is reported as a point estimate but never decides the verdict.
* **Verdict on the bounds (both ends must agree):** ``G_REQUIRED`` if ``drift_lo > 2``; ``SIMPLE_FUSION_OK`` if
  ``drift_hi <= 1.25``; ``INTERMEDIATE`` if ``1.25 < drift_lo`` and ``drift_hi <= 2``; otherwise
  ``UNDETERMINED`` (the bounds straddle a cut-off -> an exact-count re-run is required before any decision).
* **Uncertainty (sensitivity only).** Paired sequence-block bootstrap, 2000 replicates, seed 0
  (``roadobs.d1_analysis.block_weights``, identical replicates to ``eval/smiyc_wrapper.paired_block_bootstrap``),
  percentile 95% CI of ``drift_lo``, ``drift_hi``, ``drift_mid``.
* **Secondary, exact:** component-level ``fp_per_frame`` at ``t*`` per scale (official segment metrics).

CPU only, no model, no GPU. Forge run: stage ``g2``, tags ``diagnostic:D2b``, ``d2b_verdict:<V>``.
``self-test`` (also run at the start of ``analyze``, which aborts on failure): bounds vs. direct counts on
synthetic frames through the real ``make_record``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

import numpy as np  # noqa: E402

DEFAULT_TAGS = ("z0p506836-roi", "z1-roi", "z2-roi")
REF_TAG = "z1-roi"
CUT_G, CUT_SIMPLE = 2.0, 1.25


# --------------------------------------------------------------------------------------
# exact bounds from the official percentile histogram
# --------------------------------------------------------------------------------------
def fp_bounds(bc: dict[str, Any], t: float) -> tuple[int, int, float]:
    """``(lo, hi, mid)`` for ``#{negatives with score >= t}`` from a stored ``bc`` record.

    ``bc['bin_edges']`` / ``bc['fp_rel']`` are reversed (descending edges ``d_0 > d_1 > ... > d_n``);
    ``fp_rel[k]`` counts negatives in ``[d_{k+1}, d_k)`` (``k = 0`` closed above, np.histogram's last bin).
    """
    d = np.asarray(bc["bin_edges"], dtype=np.float64)
    c = np.asarray(bc["fp_rel"], dtype=np.int64)
    if d.size != c.size + 1 or np.any(np.diff(d) >= 0):
        raise ValueError("bin_edges must be strictly descending with len(fp_rel) + 1 entries")
    upper, lower = d[:-1], d[1:]
    full = lower >= t
    part = (upper > t) & ~full
    lo = int(c[full].sum())
    hi = lo + int(c[part].sum())
    frac = np.clip((upper[part] - t) / (upper[part] - lower[part]), 0.0, 1.0)
    mid = lo + float((c[part] * frac).sum())
    return lo, hi, mid


def band(lo: float, hi: float) -> str:
    if lo > CUT_G:
        return "G_REQUIRED"
    if hi <= CUT_SIMPLE:
        return "SIMPLE_FUSION_OK"
    if lo > CUT_SIMPLE and hi <= CUT_G:
        return "INTERMEDIATE"
    return "UNDETERMINED"


def drift_bounds(lo: dict[str, np.ndarray], hi: dict[str, np.ndarray], mid: dict[str, np.ndarray]
                 ) -> dict[str, np.ndarray]:
    """Pooled drift bounds; arrays may carry a leading replicate axis (sums already taken)."""
    tags = list(lo)
    with np.errstate(divide="ignore", invalid="ignore"):
        d_lo = np.max([lo[a] / hi[b] for a, b in itertools.permutations(tags, 2)], axis=0)
        d_hi = np.max([hi[a] / lo[b] for a, b in itertools.permutations(tags, 2)], axis=0)
        d_mid = np.max([mid[a] / mid[b] for a, b in itertools.permutations(tags, 2)], axis=0)
    return {"lo": d_lo, "hi": d_hi, "mid": d_mid}


# --------------------------------------------------------------------------------------
# self-test: bounds contain the direct count (synthetic frames through the real make_record)
# --------------------------------------------------------------------------------------
def self_test(seed: int = 0) -> dict[str, Any]:
    from roadobs.frame_records import make_record

    rng = np.random.default_rng(seed)
    n_checks, n_fail, n_edge_checks, n_exact_at_edges, max_rel_width = 0, 0, 0, 0, 0.0
    cases = []
    for f in range(6):
        h, w = 64 + 8 * f, 96
        lbl = np.zeros((h, w), dtype=np.uint8)
        lbl[: h // 4] = 255                                   # void band
        if f % 3:                                             # frames with and without positives
            lbl[h // 2: h // 2 + 6, 10: 10 + 4 * f] = 1
        score = rng.normal(-6.0, 1.5, size=(h, w)).astype(np.float32)
        score[lbl == 1] += 4.0
        score[rng.random((h, w)) < 0.01] = -4.5               # ties exactly at a threshold
        rec = make_record(score, lbl, [-4.5], image_id=f"syn{f}", seq_id=f"s{f % 2}", exact_ap=False)
        s16 = score.astype(np.float16).astype(np.float64)
        neg = s16[(lbl == 0)]
        if int(rec["bc"]["num_neg"]) != neg.size:
            raise AssertionError("num_neg mismatch")
        edges = np.asarray(rec["bc"]["bin_edges"], dtype=np.float64)
        ts = np.concatenate([np.linspace(-12, 4, 129), [-4.5], edges[1:-1:7]])
        for t in ts:
            lo, hi, mid = fp_bounds(rec["bc"], float(t))
            exact = int(np.count_nonzero(neg >= t))
            n_checks += 1
            ok = lo <= exact <= hi and lo <= mid <= hi
            n_fail += int(not ok)
            if t in edges[1:-1]:
                n_edge_checks += 1
                n_exact_at_edges += int(lo == hi == exact)
            if exact:
                max_rel_width = max(max_rel_width, (hi - lo) / exact)
        cases.append({"frame": f, "n_neg": int(neg.size), "n_pos": int(rec["n_pos"]), "n_bins": int(edges.size - 1)})
    # band() edges
    bands = {"2.01/3": band(2.01, 3.0), "2.0/3": band(2.0, 3.0), "1.0/1.25": band(1.0, 1.25),
             "1.3/2.0": band(1.3, 2.0), "1.2/1.3": band(1.2, 1.3), "1.9/2.1": band(1.9, 2.1)}
    want = {"2.01/3": "G_REQUIRED", "2.0/3": "UNDETERMINED", "1.0/1.25": "SIMPLE_FUSION_OK",
            "1.3/2.0": "INTERMEDIATE", "1.2/1.3": "UNDETERMINED", "1.9/2.1": "UNDETERMINED"}
    ok = n_fail == 0 and bands == want and 0 < n_edge_checks == n_exact_at_edges
    return {"ok": ok, "n_checks": n_checks, "n_fail": n_fail, "n_edge_checks": n_edge_checks,
            "n_exact_at_bin_edges": n_exact_at_edges,
            "max_rel_width_synthetic": max_rel_width, "bands": bands, "cases": cases}


# --------------------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------------------
def load_tag(out_dir: Path, tag: str, manifest_ids: list[str], manifest_sha: str) -> tuple[list[dict], list[dict]]:
    from roadobs.frame_records import merge_shards, read_shard

    paths = sorted((out_dir / tag).glob("shard-*of*.json.gz"))
    if not paths:
        raise FileNotFoundError(f"no shards for tag {tag} in {out_dir}")
    shards = [read_shard(p) for p in paths]
    if {s["manifest_sha256"] for s in shards} != {manifest_sha}:
        raise AssertionError(f"{tag}: shards were produced on a different manifest")
    recs = merge_shards(shards, manifest_ids, require_clean=True)
    return shards, recs


def cmd_analyze(args: argparse.Namespace) -> int:
    import g2_d1_oracle_resolution as d1
    from roadobs import d1_analysis as da
    from roadobs.frame_records import segment_metrics_at, sha256_file

    st = self_test()
    print(json.dumps({"self_test": {k: st[k] for k in ("ok", "n_checks", "n_fail", "n_exact_at_bin_edges")}}),
          flush=True)
    if not st["ok"]:
        raise SystemExit("self-test failed")
    t_star, t_src = d1.load_t_star()
    raw, items = d1.load_items(args.manifest)
    ids = [it["image_id"] for it in items]
    msha = sha256_file(d1.ws_path(args.manifest))
    out_dir = d1.ws_path(args.out_dir)
    tags = list(dict.fromkeys(args.tags))
    if REF_TAG not in tags or len(tags) < 2:
        raise SystemExit(f"--tags must contain {REF_TAG} and at least one other scale")
    shards_by, recs_by, z_by = {}, {}, {}
    for tag in tags:
        shards_by[tag], recs_by[tag] = load_tag(out_dir, tag, ids, msha)
        s0 = shards_by[tag][0]
        if s0["t_star"] != t_star:
            raise AssertionError(f"{tag}: t_star {s0['t_star']} != pinned {t_star}")
        z_by[tag] = float(s0["z"])
    thresholds = shards_by[REF_TAG][0]["thresholds"]
    for tag in tags:
        if shards_by[tag][0]["thresholds"] != thresholds:
            raise AssertionError(f"{tag}: stored thresholds differ from {REF_TAG}")
    t_index = shards_by[REF_TAG][0]["t_star_index"]
    if thresholds[t_index] != t_star:
        raise AssertionError("t_star_index does not point at t*")
    n_neg = np.asarray([r["bc"]["num_neg"] for r in recs_by[REF_TAG]], dtype=np.int64)
    for tag in tags:
        if not np.array_equal(n_neg, [r["bc"]["num_neg"] for r in recs_by[tag]]):
            raise AssertionError(f"{tag}: inlier pixel counts differ from {REF_TAG} (labels must be scale-free)")
    neg_tot = int(n_neg.sum())

    # per-frame bounds on the whole stored grid: [tag][t] -> (lo, hi, mid) arrays over frames
    per = {tag: np.asarray([[fp_bounds(r["bc"], float(t)) for t in thresholds] for r in recs_by[tag]],
                           dtype=np.float64) for tag in tags}            # [frames, thresholds, 3]
    tot = {tag: per[tag].sum(axis=0) for tag in tags}                    # [thresholds, 3]

    def at(ti: int, w: np.ndarray | None = None) -> dict[str, np.ndarray]:
        if w is None:
            lo = {g: tot[g][ti, 0] for g in tags}
            hi = {g: tot[g][ti, 1] for g in tags}
            mid = {g: tot[g][ti, 2] for g in tags}
        else:
            lo = {g: w @ per[g][:, ti, 0] for g in tags}
            hi = {g: w @ per[g][:, ti, 1] for g in tags}
            mid = {g: w @ per[g][:, ti, 2] for g in tags}
        return drift_bounds(lo, hi, mid)

    d = at(t_index)
    verdict = band(float(d["lo"]), float(d["hi"]))
    wts = da.block_weights([it["seq_id"] for it in items])
    db = at(t_index, wts)
    boot = {k: da._ci(np.asarray(v, dtype=np.float64)) for k, v in db.items()}
    boot_band_frac = {b: float(np.mean([band(float(a), float(c)) == b for a, c in zip(db["lo"], db["hi"])]))
                      for b in ("G_REQUIRED", "INTERMEDIATE", "SIMPLE_FUSION_OK", "UNDETERMINED")}

    per_scale = {}
    for tag in tags:
        lo, hi, mid = tot[tag][t_index]
        seg = segment_metrics_at(recs_by[tag], t_index)
        per_scale[tag] = {"z": z_by[tag], "fp_lo": int(lo), "fp_hi": int(hi), "fp_mid": mid,
                          "FPR_lo": lo / neg_tot, "FPR_hi": hi / neg_tot, "FPR_mid": mid / neg_tot,
                          "rel_width": (hi - lo) / lo if lo else math.inf,
                          "ratio_vs_z1_lo": lo / tot[REF_TAG][t_index, 1],
                          "ratio_vs_z1_hi": hi / tot[REF_TAG][t_index, 0],
                          "ratio_vs_z1_mid": mid / tot[REF_TAG][t_index, 2],
                          "component_fp_per_frame": float(seg["fp_per_frame"]),
                          "win_per_frame_mean": float(np.mean([r["n_windows"] for r in recs_by[tag]]))}
    curve = []
    for ti, t in enumerate(thresholds):
        dd = at(ti)
        row: dict[str, Any] = {"t_index": ti, "t": t, "drift_lo": float(dd["lo"]), "drift_hi": float(dd["hi"]),
                               "drift_mid": float(dd["mid"]), "band": band(float(dd["lo"]), float(dd["hi"]))}
        for tag in tags:
            row[f"{tag}/FPR_lo"] = tot[tag][ti, 0] / neg_tot
            row[f"{tag}/FPR_hi"] = tot[tag][ti, 1] / neg_tot
        curve.append(row)
    curve_sorted = sorted(curve, key=lambda r: r["t"])
    # secondary (no verdict): band over thresholds where the z=1 FPR is between 0.05% and 5%
    sens = [r for r in curve_sorted if 5e-4 <= r[f"{REF_TAG}/FPR_lo"] <= 5e-2]
    res = {"diagnostic": "D2b", "verdict": verdict, "t_star": t_star, **t_src,
           "drift_at_t_star": {k: float(v) for k, v in d.items()},
           "bootstrap": {"n_boot": da.N_BOOT, "seed": da.SEED, "ci": boot, "band_fraction": boot_band_frac},
           "per_scale_at_t_star": per_scale, "n_frames": len(ids), "n_neg_total": neg_tot,
           "sensitivity_grid_FPRz1_0.05_5pct": [{k: r[k] for k in ("t", "drift_lo", "drift_hi", "drift_mid", "band")}
                                                for r in sens],
           "self_test": st, "script_sha256": sha256_file(Path(__file__)),
           "inputs": {tag: {"z": z_by[tag], "plan_sha256": shards_by[tag][0]["plan_sha256"],
                            "worker_git_sha": shards_by[tag][0]["worker_git_sha"],
                            "shards": [sha256_file(p) for p in sorted((out_dir / tag).glob("shard-*of*.json.gz"))]}
                      for tag in tags},
           "cut_offs": {"g_required_gt": CUT_G, "simple_fusion_le": CUT_SIMPLE}}
    out_path = out_dir.parent / "d2" / "analysis-d2b.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": verdict, "drift_at_t_star": res["drift_at_t_star"],
                      "per_scale": {g: {k: per_scale[g][k] for k in ("z", "FPR_lo", "FPR_hi", "ratio_vs_z1_lo",
                                                                      "ratio_vs_z1_hi", "component_fp_per_frame")}
                                    for g in tags},
                      "boot_ci": {k: v["ci95"] for k, v in boot.items()}, "out": str(out_path.relative_to(WS)),
                      "sha256": sha256_file(out_path)}, indent=1), flush=True)
    if args.mode == "disabled":
        return 0

    from roadobs.tracking import ForgeRun

    ref = recs_by[REF_TAG]
    metrics, nan_keys = d1.summary_metrics(ref, t_index)   # contract keys: z = 1 baseline at t*
    metrics.update({"vram_peak_alloc_gib": max(s["vram_peak_alloc_gib"] for g in tags for s in shards_by[g]),
                    "vram_peak_reserved_gib": max(s["vram_peak_reserved_gib"] for g in tags for s in shards_by[g]),
                    "thresh_p": t_star, "d2b_drift_lo": float(d["lo"]), "d2b_drift_hi": float(d["hi"]),
                    "d2b_drift_mid": float(d["mid"]), "self_test_ok": float(st["ok"])})
    for k, v in boot.items():
        metrics[f"d2b_drift_{k}_ci95_lo"], metrics[f"d2b_drift_{k}_ci95_hi"] = v["ci95"]
    for g in tags:
        for k in ("FPR_lo", "FPR_hi", "FPR_mid", "ratio_vs_z1_lo", "ratio_vs_z1_hi", "ratio_vs_z1_mid",
                  "component_fp_per_frame", "win_per_frame_mean"):
            metrics[f"{g}/{k}"] = per_scale[g][k]
    nan_keys = [k for k, x in metrics.items() if isinstance(x, float) and math.isnan(x)]
    per_image = []
    for f, r in enumerate(ref):
        row = {"image_id": r["image_id"], "seq_id": r["seq_id"], "n_neg": int(n_neg[f])}
        for g in tags:
            row[f"{g}/fp_lo"], row[f"{g}/fp_hi"] = int(per[g][f, t_index, 0]), int(per[g][f, t_index, 1])
        per_image.append(row)
    with ForgeRun(stage="g2", task_id="G2-D2b-analysis", agent=args.agent, split=raw["split"], prereg_id="G2",
                  provenance=d1.provenance(args.manifest), mode=args.mode,
                  tags=("diagnostic:D2b", f"d2b_verdict:{verdict}", "oracle:upper-bound"),
                  config={"diagnostic": "D2b", "kind": "analysis", "tags": tags, "z": [z_by[g] for g in tags],
                          "common_threshold": "t* (D0 best pixel-F1)", "t_star": t_star,
                          "script_sha256": res["script_sha256"], "n_boot": da.N_BOOT, "bootstrap_seed": da.SEED,
                          "cut_offs": res["cut_offs"], "verdict": verdict}) as run:
        run.log_table("d2b_curve", curve_sorted)
        run.log_artifact_file(out_path, name="G2-D2b-analysis", artifact_type="diagnostic")
        run.finalize(n_evaluated=len(ref), n_manifest=len(items), metrics=metrics, per_image=per_image,
                     allow_nan_keys=nan_keys)
        print(f"[d2b] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--manifest", type=Path, default=Path("manifests/laf_train_g2_stride5_229.json"))
    p.add_argument("--out-dir", type=Path, default=Path("results/g2/d1"))
    p.add_argument("--tags", nargs="+", default=list(DEFAULT_TAGS))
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
