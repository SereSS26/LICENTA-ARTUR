#!/usr/bin/env python3
"""CPU parity of two pinned TRAIN-CAL UEM cache slots (audit #66 corr. 3, Claude; EXPLORE, read-only).

Compares ``uem_dd_z1_fp32`` (job V2-10, upstream fp32) with ``uem_dd_z1_tf32_wb9_naive`` (job V2-05-a, TF32 wb9) on
the same 295 TRAIN-CAL frames, read only through ``train_cal_cache.open_slot`` (committed pins enforced):

* per-pixel ``|Δllr|`` on every pixel and on evaluated pixels (label in {0, 1}): max + p99 (histogram, bin 1e-4,
  reported as the bin's upper edge, i.e. conservative); every cached array finite (``read_cached_frame``);
* ``sem_argmax`` agreement; frame-level metric deltas from the two runs' frozen-evaluator JSONs (``results/exp``),
  each JSON's ``n_evaluated == 295`` asserted.

Both maps are FP16 in the cache, so ``|Δllr|`` includes up to ~1 FP16 ulp of quantisation per map. Limits: the
DEC-008 parity rule ``|ΔAP| <= 0.1 pp`` (``r6dwwwez`` passed it on LaF-60 with ΔAP -0.000 pp) and the iter #59
profiler bound for TF32 wb9, ``max |Δllr| <= 0.08``. Nothing is written except ``--out`` (default under /tmp).

Audit #67 corr. 2 (iter #68): ``--forge-mode online`` logs the analysis as a CPU ``stage=debug`` Forge run (tier
EXPLORE) with the JSON as artifact, a 295-row per-frame table, both slot pins + checkpoint/code SHAs and this script's
SHA-256 in the config. Provenance is collected *before* the analysis and a non-disabled upload refuses a dirty tree, so
the run's ``git_sha`` is the commit whose script produced the JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(WS / "eval"))

A_TAG, B_TAG = "uem_dd_z1_fp32", "uem_dd_z1_tf32_wb9_naive"
RUN_JSON = {A_TAG: "results/exp/V2-10-uem-traincal295-fp32-cache.json",
            B_TAG: "results/exp/V2-05-uem-traincal295-tf32-wb9-cache.json"}
BIN, NBINS = 1e-4, 80000  # |Δllr| histogram: [0, 8) in 1e-4 steps + overflow
AP_LIMIT_PP, LLR_PROFILER_BOUND = 0.1, 0.08
METRICS = ("AP", "FPR95", "AUROC", "f1_mean", "sIoU_gt", "PPV", "fp_per_frame")


def p_from_hist(h: np.ndarray, over: int, q: float) -> float:
    n = int(h.sum()) + over
    k = int(np.ceil(q * n))
    c = np.cumsum(h)
    i = int(np.searchsorted(c, k))
    return float("inf") if i >= len(h) else (i + 1) * BIN


def main() -> int:
    from eval_uem_dd import load_label
    from roadobs.cache_io import npz_sha_verified_count, read_cached_frame
    from roadobs.train_cal_cache import WS as TWS, open_slot, slot_dir, SPLIT, CACHE_ROOT

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-unfrozen", action="store_true", help="TRAIN-CAL manifest not frozen yet (EXPLORE)")
    ap.add_argument("--out", default="/tmp/iter067/v2_cache_parity_traincal295.json")
    ap.add_argument("--limit", type=int, default=0, help="debug subset (0 = all 295)")
    ap.add_argument("--forge-mode", choices=("none", "disabled", "offline", "online"), default="none",
                    help="log to Forge (stage=debug, CPU analysis); 'disabled' runs the full contract as a no-op")
    ap.add_argument("--task-id", default="V2-12-parity-traincal295-fp32-vs-tf32wb9")
    args = ap.parse_args()
    prov = None
    if args.forge_mode != "none":
        from roadobs.train_cal_cache import UNFROZEN_MANIFEST, locate_manifest
        from roadobs.tracking import collect_provenance

        man_path, _ = locate_manifest(allow_unfrozen=args.allow_unfrozen)
        prov = collect_provenance(manifest_path=man_path)  # before the analysis: git_sha = producing commit
        if prov.git_dirty and args.forge_mode != "disabled":
            raise SystemExit("refusing a Forge upload from a dirty tree (stage=debug allows it; this analysis does "
                             "not): commit first")
        if not prov.hashes_verified:
            raise SystemExit(f"eval/ + manifests/ hashes not verified: {list(prov.hash_problems)}")

    slots = {}
    for tag in (A_TAG, B_TAG):
        meta, recs, items, rep = open_slot(tag, allow_unfrozen=args.allow_unfrozen)
        slots[tag] = (slot_dir(CACHE_ROOT, SPLIT, tag), recs, rep)
    raw = json.loads((TWS / slots[A_TAG][2]["manifest"]).read_text(encoding="utf-8"))
    hist = {"all": np.zeros(NBINS, np.int64), "eval": np.zeros(NBINS, np.int64)}
    over = {"all": 0, "eval": 0}
    mx = {"all": 0.0, "eval": 0.0}
    worst: list[tuple[float, str]] = []
    per_frame: list[dict[str, object]] = []
    sem_dis, n_pix, n_frames = 0, 0, 0
    ulp_max, ulp_le1, ulp_le2, llr_absmax = 0.0, 0, 0, 0.0
    items = raw["items"][: args.limit] if args.limit else raw["items"]
    for it in items:
        iid = str(it["image_id"])
        fa = read_cached_frame(slots[A_TAG][0], slots[A_TAG][1][iid])  # sha + finite checked
        fb = read_cached_frame(slots[B_TAG][0], slots[B_TAG][1][iid])
        if fa["llr"].shape != fb["llr"].shape:
            raise SystemExit(f"{iid}: shape {fa['llr'].shape} != {fb['llr'].shape}")
        a32, b32 = fa["llr"].astype(np.float32), fb["llr"].astype(np.float32)
        d = np.abs(a32 - b32)
        # in FP16 ulps of the larger magnitude: separates cache quantisation from the TF32 deviation
        ulp = np.spacing(np.maximum(np.abs(a32), np.abs(b32)).astype(np.float16)).astype(np.float32)
        u = d / ulp
        ulp_max = max(ulp_max, float(u.max()))
        ulp_le1 += int((u <= 1.0).sum())
        ulp_le2 += int((u <= 2.0).sum())
        llr_absmax = max(llr_absmax, float(np.abs(a32).max()))
        lbl = load_label(TWS / it["label"], raw.get("label_remap", {}))
        ev = (lbl == 0) | (lbl == 1)
        for k, v in (("all", d.ravel()), ("eval", d[ev])):
            idx = np.floor(v / BIN).astype(np.int64)
            over[k] += int((idx >= NBINS).sum())
            hist[k] += np.bincount(idx[idx < NBINS], minlength=NBINS)
            if v.size:
                mx[k] = max(mx[k], float(v.max()))
        worst.append((float(d.max()), iid))
        sd = int((fa["sem_argmax"] != fb["sem_argmax"]).sum())
        per_frame.append({"image_id": iid, "max_abs_dllr": float(d.max()),
                          "max_abs_dllr_eval": float(d[ev].max()) if ev.any() else float("nan"),
                          "frac_le_1ulp": float((u <= 1.0).mean()), "sem_argmax_disagree_frac": sd / d.size,
                          "n_eval_px": int(ev.sum())})
        sem_dis += sd
        n_pix += d.size
        n_frames += 1
    worst.sort(reverse=True)
    runs = {}
    for tag, rel in RUN_JSON.items():
        j = json.loads((WS / rel).read_text(encoding="utf-8"))
        n_ev = int(j.get("n_evaluated", j.get("metrics", {}).get("n_evaluated", -1)))
        assert n_ev == 295, (tag, n_ev)
        runs[tag] = {"json": rel, "n_evaluated": n_ev, **{m: j["metrics"].get(m) for m in METRICS}}
    deltas_pp = {m: (100.0 * (runs[B_TAG][m] - runs[A_TAG][m]) if m != "fp_per_frame" else
                     runs[B_TAG][m] - runs[A_TAG][m])
                 for m in METRICS if runs[A_TAG][m] is not None and runs[B_TAG][m] is not None}
    out = {
        "a": A_TAG, "b": B_TAG, "n_frames": n_frames, "n_pixels": n_pix,
        "slot_reports": {t: s[2] for t, s in slots.items()},
        "abs_dllr": {k: {"max": mx[k], "p99_upper": p_from_hist(hist[k], over[k], 0.99),
                         "p999_upper": p_from_hist(hist[k], over[k], 0.999), "n_over_8": over[k]} for k in hist},
        "worst_frames": worst[:5],
        "abs_dllr_fp16_ulps": {"max": ulp_max, "frac_le_1ulp": ulp_le1 / max(n_pix, 1),
                               "frac_le_2ulp": ulp_le2 / max(n_pix, 1)},
        "fp32_llr_absmax": llr_absmax,
        "sem_argmax_disagree_frac": sem_dis / max(n_pix, 1),
        "runs": runs, "delta_b_minus_a": deltas_pp,
        "limits": {"abs_dAP_pp": AP_LIMIT_PP, "profiler_max_abs_dllr": LLR_PROFILER_BOUND},
    }
    out["n_npz_sha_verified_at_read"] = npz_sha_verified_count()  # audit #68 corr. 2
    out["pass_ap"] = abs(deltas_pp["AP"]) <= AP_LIMIT_PP
    out["within_profiler_llr_bound"] = mx["eval"] <= LLR_PROFILER_BOUND
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    if prov is not None:
        forge_upload(args, prov, out, per_frame, n_manifest=len(items))
    return 0


def summary_metrics(out: dict) -> dict[str, float]:
    m: dict[str, float] = {"n_pixels": float(out["n_pixels"]), "fp32_llr_absmax": out["fp32_llr_absmax"],
                           "sem_argmax_disagree_frac": out["sem_argmax_disagree_frac"],
                           "pass_ap": float(out["pass_ap"]),
                           "n_npz_sha_verified_at_read": float(out.get("n_npz_sha_verified_at_read", -1)),
                           "within_profiler_llr_bound": float(out["within_profiler_llr_bound"])}
    for k, v in out["abs_dllr"].items():
        m.update({f"abs_dllr_{k}/{q}": float(x) for q, x in v.items()})
    m.update({f"abs_dllr_fp16_ulps/{q}": float(x) for q, x in out["abs_dllr_fp16_ulps"].items()})
    m.update({f"delta_b_minus_a/{k}": float(v) for k, v in out["delta_b_minus_a"].items()})
    for tag, r in out["runs"].items():
        m.update({f"run/{tag}/{k}": float(v) for k, v in r.items() if isinstance(v, (int, float)) and v is not None})
    return m


def forge_upload(args: argparse.Namespace, prov, out: dict, per_frame: list, *, n_manifest: int) -> str | None:
    """Full ForgeRun contract (``disabled`` = no-op wandb, same checks). Non-finite values -> NaN, keys listed."""
    import math

    from roadobs.governance import tier_tags
    from roadobs.tracking import ForgeRun
    from roadobs.train_cal_cache import SLOT_PINS, TRAIN_CAL_MANIFEST_SHA256, expected_cache_key

    metrics = summary_metrics(out)
    inf_keys = sorted(k for k, v in metrics.items() if math.isinf(v))
    metrics = {k: (float("nan") if math.isinf(v) else v) for k, v in metrics.items()}
    slot_cfg = {}
    for tag in (A_TAG, B_TAG):
        _, detail = expected_cache_key(tag, SLOT_PINS[tag]["git_sha"], TRAIN_CAL_MANIFEST_SHA256)
        slot_cfg[tag] = {"pin": SLOT_PINS[tag], "open_slot_report": out["slot_reports"][tag], **detail}
    script = Path(__file__).resolve()
    cfg = {
        "analysis": "cache parity fp32 (V2-10) vs TF32 wb9 (V2-05-a), TRAIN-CAL-295, CPU from FP16 cache",
        "experiment_id": "V2-PARITY-TRAINCAL", "tier": "EXPLORE", "device": "cpu",
        "slot_a": A_TAG, "slot_b": B_TAG, "slots": slot_cfg,
        "analysis_script": str(script.relative_to(WS)),
        "analysis_script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "run_json_sha256": {t: hashlib.sha256((WS / r).read_bytes()).hexdigest() for t, r in RUN_JSON.items()},
        "out_json_sha256": hashlib.sha256(Path(args.out).read_bytes()).hexdigest(),
        "limits": out["limits"], "inf_keys": inf_keys, "limit": args.limit,
        "decision": "regime (b) UEM uses slot uem_dd_z1_fp32 (same variant as CONFIRM LaF-229); TF32 = fast mode",
        "latency_scope": "n/a (offline CPU analysis of cached maps)",
    }
    split = "TRAIN-CAL-v1"
    with ForgeRun(stage="debug", task_id=args.task_id, agent="claude", split=split, prereg_id="PREREG_V2",
                  provenance=prov, config=cfg, mode=args.forge_mode,
                  tags=("parity", "cpu-analysis", *tier_tags(split))) as run:
        run.log_artifact_file(args.out, name=f"{args.task_id}-json", artifact_type="diagnostic")
        run.finalize(n_evaluated=out["n_frames"], n_manifest=n_manifest, metrics=metrics, per_image=per_frame,
                     allow_nan_keys={k for k, v in metrics.items() if math.isnan(v)}, log_rich_charts=False)
        print(f"[v2_cache_parity] Forge ({args.forge_mode}): run_id={run.run_id} url={run.url}", flush=True)
        return run.run_id


if __name__ == "__main__":
    raise SystemExit(main())
