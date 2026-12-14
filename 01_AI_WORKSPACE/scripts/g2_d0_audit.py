#!/usr/bin/env python3
"""G2 Diagnostic D0 (statistical power): audit of UEM D-D misses on small obstacles (DEV-real).

CPU-only. Reads the per-component output of a finished UEM D-D evaluation run (default: the
G2-D0 run on ``laf_train_g2_stride5_229.json``, Forge ``m4n7g7dw``), recomputes nothing on the
GPU and writes ``results/g2/G2-D0-audit.json`` + an online Forge run linked to the parent run.

Pre-declared definitions (coord/COUNCIL/round-2-claude-opus-xhigh.md, "G2 rafinat"):
- population: GT components with native area 50 <= a < 1024 px (bins 50_256 + 256_1024);
  ``lt50`` components are reported but cannot be detected by the official evaluator;
- operating point: the parent run's official best pixel-F1 threshold ``t*`` (``thresh_p``);
- miss (primary): sIoU_gt < 0.5, i.e. not a TP at the central official sIoU threshold
  (same counting as ``tp_50``/``fn_50``);
- miss (strict): sIoU_gt < 0.25, i.e. a FN at all 11 official sIoU thresholds;
- verdict: GO if n_miss >= 40 in >= 10 sequences; WEAK if 20 <= n_miss < 40;
  STOP if n_miss < 20 and small-object recall >= 0.90 (anything else: WEAK).
Uncertainty: sequence-block bootstrap (whole sequences resampled, 2000 draws, seed 0), as
in ``eval/smiyc_wrapper.paired_block_bootstrap``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))

SMALL_BINS = ("50_256", "256_1024")
GO_MIN_MISSES, GO_MIN_SEQS, WEAK_MIN_MISSES, STOP_MIN_RECALL = 40, 10, 20, 0.90
N_BOOT, SEED = 2000, 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verdict(n_miss: int, n_seq: int, recall_small: float) -> str:
    if n_miss >= GO_MIN_MISSES and n_seq >= GO_MIN_SEQS:
        return "GO"
    if n_miss < WEAK_MIN_MISSES and recall_small >= STOP_MIN_RECALL:
        return "STOP"
    return "WEAK"


def miss_stats(comps: list[dict[str, Any]], siou_thr: float) -> dict[str, Any]:
    small = [c for c in comps if c["area_bin"] in SMALL_BINS]
    misses = [c for c in small if c["sIoU"] < siou_thr]
    seqs = {c["seq_id"] for c in misses}
    recall = float(np.mean([c["hit_frac"] for c in small])) if small else float("nan")
    return {"n_small": len(small), "n_miss": len(misses), "n_seq_with_miss": len(seqs),
            "recall_small": recall, "verdict": verdict(len(misses), len(seqs), recall)}


def bootstrap(comps: list[dict[str, Any]], seq_ids: list[str]) -> dict[str, Any]:
    by_seq: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in comps:
        by_seq[c["seq_id"]].append(c)
    rng = np.random.default_rng(SEED)
    n_seq = len(seq_ids)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(N_BOOT):
        sample = [c for k in rng.integers(0, n_seq, size=n_seq) for c in by_seq.get(seq_ids[k], ())]
        # n_seq_with_miss counts *distinct* sequences: a sequence drawn twice counts once (conservative)
        for name, thr in (("primary", 0.5), ("strict", 0.25)):
            s = miss_stats(sample, thr)
            draws[f"{name}_n_miss"].append(s["n_miss"])
            draws[f"{name}_go"].append(float(s["verdict"] == "GO"))
            if name == "primary":
                draws["recall_small"].append(s["recall_small"])
    out: dict[str, Any] = {"n_boot": N_BOOT, "seed": SEED, "n_sequences": n_seq}
    for key, vals in draws.items():
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if key.endswith("_go"):
            out[f"p_{key}"] = float(arr.mean())
        else:
            lo, hi = np.quantile(arr, [0.025, 0.975])
            out[f"{key}_ci95"] = [float(lo), float(hi)]
    return out


def audit(d0: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    items = manifest["items"]
    ids = [it["image_id"] for it in items]
    seq_of = {it["image_id"]: it["seq_id"] for it in items}
    if not (d0["n_evaluated"] == d0["n_manifest"] == len(items) == len(d0["per_image"])):
        raise AssertionError("D0 run skipped images: n_evaluated/n_manifest/per_image/manifest disagree")
    if [r["image_id"] for r in d0["per_image"]] != ids:
        raise AssertionError("per_image order/ids differ from manifest")
    comps = d0["per_component"]
    for c in comps:
        if seq_of.get(c["image_id"]) != c["seq_id"]:
            raise AssertionError(f"component {c['image_id']}#{c['comp_idx']} not in manifest / wrong seq_id")
    m = d0["metrics"]
    # fidelity: per-component rows must reproduce the parent's official aggregates exactly
    for b in ("lt50", *SMALL_BINS, "1024_4096", "4096_inf"):
        hf = [c["hit_frac"] for c in comps if c["area_bin"] == b]
        if len(hf) != int(m[f"n_comp_bin_{b}"]) or (hf and abs(np.mean(hf) - m[f"recall_bin_{b}"]) > 1e-12):
            raise AssertionError(f"per_component rows do not reproduce recall_bin_{b}")
    if sum(c["sIoU"] >= 0.5 for c in comps) != int(m["tp_50"]):
        raise AssertionError("per_component rows do not reproduce tp_50")

    seq_ids = sorted({it["seq_id"] for it in items})
    primary, strict = miss_stats(comps, 0.5), miss_stats(comps, 0.25)
    small = [c for c in comps if c["area_bin"] in SMALL_BINS]
    misses = [c for c in small if c["sIoU"] < 0.5]
    per_bin = {}
    for b in SMALL_BINS:
        cb = [c for c in small if c["area_bin"] == b]
        per_bin[b] = {"n": len(cb), "n_miss": sum(c["sIoU"] < 0.5 for c in cb),
                      "n_miss_strict": sum(c["sIoU"] < 0.25 for c in cb),
                      "n_zero_overlap": sum(c["sIoU"] == 0.0 for c in cb)}
    per_seq = []
    for s in seq_ids:
        cs = [c for c in small if c["seq_id"] == s]
        per_seq.append({"seq_id": s, "n_small": len(cs), "n_miss": sum(c["sIoU"] < 0.5 for c in cs),
                        "n_miss_strict": sum(c["sIoU"] < 0.25 for c in cs)})
    miss_counts = sorted((r["n_miss"] for r in per_seq), reverse=True)
    frames_with_miss = sorted({c["image_id"] for c in misses})
    return {
        "definitions": {"population_area_px": [50, 1024], "miss_primary": "sIoU_gt < 0.5",
                        "miss_strict": "sIoU_gt < 0.25", "operating_point": "parent thresh_p (best pixel-F1)",
                        "go": f"n_miss >= {GO_MIN_MISSES} in >= {GO_MIN_SEQS} sequences",
                        "weak": f"{WEAK_MIN_MISSES} <= n_miss < {GO_MIN_MISSES}",
                        "stop": f"n_miss < {WEAK_MIN_MISSES} and recall_small >= {STOP_MIN_RECALL}"},
        "thresh_p": m["thresh_p"],
        "verdict": primary["verdict"],
        "verdict_robust": primary["verdict"] == strict["verdict"],
        "primary": primary,
        "strict": strict,
        "per_bin": per_bin,
        "lt50": {"n": int(m["n_comp_bin_lt50"]), "recall": m["recall_bin_lt50"]},
        "n_seq_total": len(seq_ids),
        "n_seq_with_small_gt": sum(r["n_small"] > 0 for r in per_seq),
        "top1_seq_miss_share": miss_counts[0] / max(1, primary["n_miss"]),
        "top3_seq_miss_share": sum(miss_counts[:3]) / max(1, primary["n_miss"]),
        "n_frames_with_small_miss": len(frames_with_miss),
        "frames_with_small_miss": frames_with_miss,
        "bootstrap": bootstrap(comps, seq_ids),
        "per_seq": per_seq,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--d0-json", type=Path, default=WS / "results/g2/G2-D0-laf-stride5.json")
    ap.add_argument("--parent-run", default="m4n7g7dw", help="Forge run id of the evaluated D0 run")
    ap.add_argument("--out", type=Path, default=WS / "results/g2/G2-D0-audit.json")
    ap.add_argument("--task-id", default="G2-D0-audit")
    ap.add_argument("--agent", default="claude")
    ap.add_argument("--stage", default="g2", choices=("debug", "g2"))
    ap.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    args = ap.parse_args()

    d0_path = args.d0_json if args.d0_json.is_absolute() else WS / args.d0_json
    d0 = json.loads(d0_path.read_text(encoding="utf-8"))
    manifest_path = WS / d0["manifest"]
    res = audit(d0, json.loads(manifest_path.read_text(encoding="utf-8")))
    res.update({"parent_run": args.parent_run, "parent_json": str(d0_path.relative_to(WS)),
                "parent_json_sha256": sha256_file(d0_path), "manifest": d0["manifest"],
                "manifest_sha256": sha256_file(manifest_path)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    p, s, bs = res["primary"], res["strict"], res["bootstrap"]
    print(json.dumps({"verdict": res["verdict"], "verdict_robust": res["verdict_robust"], "primary": p,
                      "strict": s, "per_bin": res["per_bin"], "top3_seq_miss_share": res["top3_seq_miss_share"],
                      "n_frames_with_small_miss": res["n_frames_with_small_miss"],
                      "bootstrap": {k: v for k, v in bs.items()}}, indent=2), flush=True)
    if args.mode == "disabled":
        return 0

    from roadobs.inference.uem_dd import CKPT_DIR, DINO_PTH
    from roadobs.tracking import ForgeRun, collect_provenance

    prov = collect_provenance(
        ckpt_paths={"d_d": CKPT_DIR / "d_d.ckpt", "linear_segmentor": CKPT_DIR / "linear-segmentor.ckpt",
                    "dinov2_vitb14_reg4": DINO_PTH},
        manifest_path=manifest_path,
    )
    metrics = dict(d0["metrics"])  # parent summary (required eval keys) + derived d0_* scalars
    metrics.update({
        "d0_go": float(res["verdict"] == "GO"), "d0_verdict_robust": float(res["verdict_robust"]),
        "d0_n_small": p["n_small"], "d0_n_miss": p["n_miss"], "d0_n_seq_with_miss": p["n_seq_with_miss"],
        "d0_n_miss_strict": s["n_miss"], "d0_n_seq_with_miss_strict": s["n_seq_with_miss"],
        "d0_recall_small": p["recall_small"], "d0_top3_seq_miss_share": res["top3_seq_miss_share"],
        "d0_n_frames_with_small_miss": res["n_frames_with_small_miss"],
        "d0_n_miss_ci95_lo": bs["primary_n_miss_ci95"][0], "d0_n_miss_ci95_hi": bs["primary_n_miss_ci95"][1],
        "d0_recall_small_ci95_lo": bs["recall_small_ci95"][0], "d0_recall_small_ci95_hi": bs["recall_small_ci95"][1],
        "d0_p_go_boot": bs["p_primary_go"], "d0_p_go_boot_strict": bs["p_strict_go"],
    })
    allow_nan = {k for k, v in metrics.items() if isinstance(v, float) and np.isnan(v)}
    cfg = {"diagnostic": "D0", "parent_run": args.parent_run, "parent_json_sha256": res["parent_json_sha256"],
           "verdict": res["verdict"], "population_area_px": [50, 1024], "n_boot": N_BOOT, "boot_seed": SEED}
    with ForgeRun(stage=args.stage, task_id=args.task_id, agent=args.agent, split=d0["split"], prereg_id="G2",
                  provenance=prov, config=cfg, mode=args.mode, tags=("diagnostic:D0", f"d0:{res['verdict']}")) as run:
        run.log_table("d0_per_seq", res["per_seq"])
        run.log_artifact_file(args.out, name=f"{args.task_id}-json", artifact_type="diagnostic")
        run.finalize(n_evaluated=d0["n_evaluated"], n_manifest=d0["n_manifest"], metrics=metrics,
                     per_component=[{**c, "small": c["area_bin"] in SMALL_BINS, "miss": c["sIoU"] < 0.5}
                                    for c in d0["per_component"]],
                     allow_nan_keys=allow_nan)
        print(f"[g2_d0_audit] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
