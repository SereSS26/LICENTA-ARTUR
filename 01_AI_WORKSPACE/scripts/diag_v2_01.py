#!/usr/bin/env python3
"""DIAG-V2-01 (PREREG_V2 §2): UEM <-> FlowCLAS complementarity + 0-parameter Fisher fusion baseline (E05).

CPU only (reads JSON results and DEC-008 FP16 caches; never touches the GPU, HOLDOUT or SOS).

Subcommands
-----------
``complementarity``  Of the 92 UEM D-D small GT obstacles (50-1024 px) with **zero overlap** (``sIoU == 0.0``) in the
                     D0 parent run (``results/g2/G2-D0-laf-stride5.json``, pinned sha below), how many does FlowCLAS
                     (F-raw / F-official+SAM, each at its own best-pixel-F1 ``thresh_p``) overlap / hit at sIoU >= .25 / .5?
                     GT components come from the frozen evaluator, so ``(image_id, comp_idx)`` identifies the same GT
                     blob in both runs; ``area_px`` equality is asserted per component. Also reports the reverse
                     direction and the oracle-OR recall upper bound (no fusion rule; descriptive only).
``fisher``           E05: ``S(v) = -sum_m log q_m(v)``, ``q_m(v) = (1 + #{u in R : s_m(u) >= s_m(v)}) / (1 + |R|)``
                     with ``R`` = hole-filled road predicted by UEM (``sem_argmax == 0``), fallback = lower image half
                     when ``|R| < 1000``. Experts = UEM ``llr`` + FlowCLAS ``score_raw`` (**E05 primary, fixed here
                     before any fused number exists**; ``--flowclas-key score_sam`` = informative variant, never on
                     LaF-229). Evaluated with the frozen ``eval/smiyc_wrapper.py``; 0 parameters, 0 fitting.

Governance (PREREG_V2 §1, corrected in iter #58 after audit #57 obs. 3): RA-60 = EXPLORE (parity / descriptive);
OT-val-30 + AT-val-10 = **SELECT = CONFIRM** (IC95 sequence-block bootstrap, 2000 reps, seed 0); LaF-229 = CONFIRM
(E05 = slot #3 of §3). Every CONFIRM evaluation must match a config hash committed beforehand in
``configs/method/v2_confirm_registry.json`` (``roadobs.governance.require_registered``); the iter-#57 docstring that
labelled OT/AT as EXPLORE was wrong (deviation ``DEV-V2-001`` in the registry). Cache reads pin
``(cache_key, git_sha, frames_jsonl_sha256)`` from the registered config (audit #57 obs. 2).

Forge (audit #57 obs. 1): real checkpoint hashes of both experts, latency / VRAM keys present but NaN with
``latency_scope=offline_cpu_from_cache`` (these diagnostics never run a network; end-to-end latency belongs to
V2-08-efficiency), per-image (n_manifest rows) and per-component tables, full ``stage=exp`` path covered by
``--self-test`` (git_state patched clean, ``mode=disabled``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

D0_PARENT = "results/g2/G2-D0-laf-stride5.json"
D0_PARENT_SHA256 = "9d6cfbf46ffb13a486f2ea2b4bb404b00300934f43a4e994813cf9bfb82d21d4"
SMALL_BINS = ("50_256", "256_1024")
N_D0_ZERO = 92  # 64 (50_256) + 28 (256_1024), results/g2/G2-D0-audit.json per_bin n_zero_overlap
ROAD_TRAIN_ID = 0
MIN_ROAD_PX = 1000
FORBIDDEN = ("holdout", "sos", "noknown", "fishyscapes")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _refuse_forbidden(*texts: str) -> None:
    for t in texts:
        if any(tok in str(t).lower() for tok in FORBIDDEN):
            raise SystemExit(f"refused: {t!r} touches HOLDOUT/SOS")


# ---------------------------------------------------------------------------------------------- core math
def road_reference(sem_argmax: np.ndarray) -> tuple[np.ndarray, bool]:
    """``R`` = hole-filled predicted road; lower-half fallback if ``|R| < MIN_ROAD_PX``. Returns (mask, used_fallback)."""
    from scipy.ndimage import binary_fill_holes

    r = binary_fill_holes(sem_argmax == ROAD_TRAIN_ID)
    if int(r.sum()) >= MIN_ROAD_PX:
        return r, False
    fb = np.zeros_like(r, dtype=bool)
    fb[r.shape[0] // 2:, :] = True
    return fb, True


def q_rank(score: np.ndarray, ref_mask: np.ndarray) -> np.ndarray:
    """``q(v) = (1 + #{u in R : s(u) >= s(v)}) / (1 + |R|)`` for every pixel v (float64, in (0, 1])."""
    s = np.asarray(score, dtype=np.float64)
    ref = np.sort(s[ref_mask].ravel())
    n = ref.size
    n_lt = np.searchsorted(ref, s.ravel(), side="left")  # #{u in R : s(u) < s(v)}
    return ((1.0 + (n - n_lt)) / (1.0 + n)).reshape(s.shape)


def fisher_score(scores: list[np.ndarray], ref_mask: np.ndarray) -> np.ndarray:
    out = np.zeros(scores[0].shape, dtype=np.float64)
    for s in scores:
        out -= np.log(q_rank(s, ref_mask))
    return out.astype(np.float32)


# ---------------------------------------------------------------------------------------------- complementarity
def complementarity(uem: dict[str, Any], other: dict[str, Any], *, expect_zero: int | None = N_D0_ZERO) -> dict[str, Any]:
    o_idx = {(c["image_id"], c["comp_idx"]): c for c in other["per_component"]}
    u_small = [c for c in uem["per_component"] if c["area_bin"] in SMALL_BINS]
    for c in u_small:
        oc = o_idx.get((c["image_id"], c["comp_idx"]))
        if oc is None or oc["area_px"] != c["area_px"]:
            raise ValueError(f"GT component mismatch at {(c['image_id'], c['comp_idx'])}: {c.get('area_px')} vs "
                             f"{None if oc is None else oc['area_px']}")
    zero = [c for c in u_small if c["sIoU"] == 0.0]
    if expect_zero is not None and len(zero) != expect_zero:
        raise ValueError(f"{len(zero)} UEM zero-overlap small comps != expected {expect_zero}")

    def counts(pop: list[dict[str, Any]], idx: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
        res: dict[str, Any] = {}
        for b in (*SMALL_BINS, "all"):
            cb = [c for c in pop if b == "all" or c["area_bin"] == b]
            s = [idx[(c["image_id"], c["comp_idx"])]["sIoU"] for c in cb]
            res[b] = {"n": len(cb), "any_overlap": int(sum(x > 0.0 for x in s)),
                      "siou_ge_025": int(sum(x >= 0.25 for x in s)), "siou_ge_05": int(sum(x >= 0.5 for x in s)),
                      "n_seq": len({c["seq_id"] for c in cb})}
        return res

    u_idx = {(c["image_id"], c["comp_idx"]): c for c in uem["per_component"]}
    o_zero = [o_idx[(c["image_id"], c["comp_idx"])] for c in u_small
              if o_idx[(c["image_id"], c["comp_idx"])]["sIoU"] == 0.0]
    hit = lambda d, c: d[(c["image_id"], c["comp_idx"])]["sIoU"] >= 0.5  # noqa: E731
    n_small = len(u_small)
    return {
        "n_small": n_small,
        "uem_zero_overlap_caught_by_other": counts(zero, o_idx),
        "other_zero_overlap_caught_by_uem": counts(o_zero, u_idx),
        "n_other_zero_overlap": len(o_zero),
        "recall50_small_uem": sum(hit(u_idx, c) for c in u_small) / n_small,
        "recall50_small_other": sum(hit(o_idx, c) for c in u_small) / n_small,
        "recall50_small_oracle_or": sum(hit(u_idx, c) or hit(o_idx, c) for c in u_small) / n_small,
        "both_zero_overlap": sum(1 for c in zero if o_idx[(c["image_id"], c["comp_idx"])]["sIoU"] == 0.0),
    }


# ---------------------------------------------------------------------------------------------- split table
# split -> (manifest, track, short tag used by the iter-#57 result file names)
SPLITS: dict[str, tuple[str, str, str]] = {
    "RA-classic-60": ("manifests/road_anomaly_60.json", "anomaly", "ra60"),
    "SMIYC-OT-val-30": ("manifests/smiyc_ot_val_30.json", "obstacle", "ot30"),
    "SMIYC-AT-val-10": ("manifests/smiyc_at_val_10.json", "anomaly", "at10"),
    "LaF-train-G2-stride5-229": ("manifests/laf_train_g2_stride5_229.json", "obstacle", "laf229"),
}
UEM_CACHE_TAG = "uem_dd_z1_fp32"
FLOWCLAS_CACHE_TAG = "flowclas_official_sam"
BOOT_STATS = ("AP", "f1_mean", "recall_bin_50_256", "fp_per_frame")
N_BOOT, BOOT_SEED = 2000, 0
LAT_KEYS = ("lat_p50_ms", "lat_p95_ms", "vram_peak_alloc_gib", "vram_peak_reserved_gib")


def uem_ckpts() -> dict[str, Path]:
    from roadobs.inference.uem_dd import CKPT_DIR, DINO_PTH
    return {"uem_d_d": CKPT_DIR / "d_d.ckpt", "uem_linear_segmentor": CKPT_DIR / "linear-segmentor.ckpt",
            "uem_dinov2_vitb14_reg4": DINO_PTH}


def flowclas_ckpts(with_sam: bool) -> dict[str, Path]:
    d = WS / "checkpoints" / "flowclas"
    c = {"flowclas_best_cityscapes": d / "best_cityscapes.ckpt", "flowclas_rein_dinov2l_city": d / "rein_dinov2l_city.pth",
         "flowclas_dinov2_vitl14": d / "dinov2_vitl14_pretrain.pth"}
    if with_sam:
        c["sam2_1_hiera_l"] = d / "sam2.1_hiera_large.pt"
    return c


def offline_latency_block() -> dict[str, float]:
    """Contract keys for CPU diagnostics computed from caches: present, NaN, scope logged in the config."""
    return {k: float("nan") for k in LAT_KEYS}


# ---------------------------------------------------------------------------------------------- Forge helpers
def _wait_clean_tree(max_wait_min: float, poll_s: float = 30.0) -> None:
    def dirty() -> list[str]:
        r = subprocess.run(["git", "-C", str(WS), "status", "--porcelain"], capture_output=True, text=True, timeout=60)
        return [ln for ln in r.stdout.splitlines() if ln.strip()] if r.returncode == 0 else ["<git status failed>"]
    t0, d = time.time(), dirty()
    while d and time.time() - t0 < max_wait_min * 60.0:
        print(f"[diag_v2_01] tree dirty ({d[:3]}); waiting before Forge upload", flush=True)
        time.sleep(poll_s)
        d = dirty()


def _forge(args: argparse.Namespace, *, split: str, manifest: Path, metrics: dict[str, Any], cfg: dict[str, Any],
           ckpts: dict[str, Path], n_eval: int, n_man: int, per_image: list[dict[str, Any]],
           per_component: list[dict[str, Any]], out_json: Path, tags: tuple[str, ...]) -> str | None:
    """Full ForgeRun contract on every mode (``disabled`` = wandb no-op, same checks): the iter-#57 early return on
    ``mode=disabled`` is why the broken stage=exp path was never exercised."""
    from roadobs.governance import tier_tags
    from roadobs.tracking import ForgeRun, collect_provenance

    if not ckpts:
        raise ValueError("diagnostic Forge run needs the experts' checkpoint paths (stage=exp refuses ckpt 'none')")
    if args.stage == "exp" and args.mode != "disabled":
        _wait_clean_tree(args.clean_wait_min)
    prov = collect_provenance(ckpt_paths=ckpts, manifest_path=manifest)
    allow_nan = {k for k, v in metrics.items() if isinstance(v, float) and np.isnan(v)}
    # ForgeRun refuses user keys that shadow contract keys (provenance + run identity): prefix them, never drop them
    reserved = set(prov.as_config()) | {"stage", "task_id", "agent", "split", "prereg_id", "seed", "queue_job_id",
                                        "python", "wandb_version"}
    cfg = {(f"cfg_{k}" if k in reserved else k): v for k, v in cfg.items()}
    cfg["latency_scope"] = "offline_cpu_from_cache (NaN by design; end-to-end in V2-08-efficiency)"
    with ForgeRun(stage=args.stage, task_id=args.task_id, agent="claude", split=split, prereg_id="PREREG_V2",
                  provenance=prov, config=cfg, mode=args.mode, tags=(*tags, *tier_tags(split))) as run:
        run.log_artifact_file(out_json, name=f"{args.task_id}-json", artifact_type="diagnostic")
        run.finalize(n_evaluated=n_eval, n_manifest=n_man, metrics=metrics, per_image=per_image,
                     per_component=per_component or None, allow_nan_keys=allow_nan)
        print(f"[diag_v2_01] Forge ({args.mode}): run_id={run.run_id} url={run.url}", flush=True)
        return run.run_id


# ---------------------------------------------------------------------------------------------- complementarity
def complementarity_tables(uem: dict[str, Any], fl: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """per_image: one row per manifest frame; per_component: the UEM zero-overlap small comps (the 92)."""
    raw_i = {(c["image_id"], c["comp_idx"]): c for c in fl["raw"]["per_component"]}
    sam_i = {(c["image_id"], c["comp_idx"]): c for c in fl["sam"]["per_component"]} if fl.get("sam") else {}
    zero = [c for c in uem["per_component"] if c["area_bin"] in SMALL_BINS and c["sIoU"] == 0.0]
    comp_rows = []
    for c in zero:
        k = (c["image_id"], c["comp_idx"])
        comp_rows.append({"image_id": c["image_id"], "seq_id": c["seq_id"], "comp_idx": int(c["comp_idx"]),
                          "area_px": int(c["area_px"]), "area_bin": c["area_bin"], "uem_sIoU": float(c["sIoU"]),
                          "raw_sIoU": float(raw_i[k]["sIoU"]),
                          "sam_sIoU": float(sam_i[k]["sIoU"]) if sam_i else float("nan")})
    by_img: dict[str, list[dict[str, Any]]] = {}
    for r in comp_rows:
        by_img.setdefault(r["image_id"], []).append(r)
    small_by_img: dict[str, int] = {}
    for c in uem["per_component"]:
        if c["area_bin"] in SMALL_BINS:
            small_by_img[c["image_id"]] = small_by_img.get(c["image_id"], 0) + 1
    img_rows = []
    for r in uem["per_image"]:
        z = by_img.get(r["image_id"], [])
        img_rows.append({"image_id": r["image_id"], "seq_id": r["seq_id"],
                         "n_small_gt": int(small_by_img.get(r["image_id"], 0)), "n_uem_zero_small": len(z),
                         "n_caught_raw_any": sum(x["raw_sIoU"] > 0 for x in z),
                         "n_caught_raw_siou05": sum(x["raw_sIoU"] >= 0.5 for x in z),
                         "n_caught_sam_any": sum(x["sam_sIoU"] > 0 for x in z),
                         "n_caught_sam_siou05": sum(x["sam_sIoU"] >= 0.5 for x in z)})
    return img_rows, comp_rows


def cmd_complementarity(args: argparse.Namespace) -> int:
    d0p = WS / D0_PARENT
    if sha256_file(d0p) != D0_PARENT_SHA256:
        raise SystemExit(f"D0 parent sha mismatch: {d0p}")
    uem = json.loads(d0p.read_text(encoding="utf-8"))
    fpath = WS / args.flowclas_json
    fl = json.loads(fpath.read_text(encoding="utf-8"))
    if (fl["manifest"] != uem["manifest"] or fl["n_evaluated"] != fl["n_manifest"]
            or fl["n_manifest"] != uem["n_manifest"]):
        raise SystemExit("manifest / n_evaluated mismatch between UEM D0 parent and FlowCLAS run")
    res: dict[str, Any] = {"uem_parent": D0_PARENT, "uem_parent_sha256": D0_PARENT_SHA256,
                           "flowclas_json": str(args.flowclas_json), "flowclas_json_sha256": sha256_file(fpath),
                           "flowclas_queue_job": fl.get("queue_job"), "flowclas_git_sha": fl.get("git_sha"),
                           "variants": {}}
    # determinism side-check: the iter-#57 UEM LaF-229 re-run (cache job) must reproduce D0 component-for-component
    rerun_p = WS / "results/exp/V2-03-uem-laf229-fp32-cache.json"
    if rerun_p.exists():
        rr = json.loads(rerun_p.read_text(encoding="utf-8"))
        a = {(c["image_id"], c["comp_idx"]): c["sIoU"] for c in uem["per_component"]}
        b = {(c["image_id"], c["comp_idx"]): c["sIoU"] for c in rr["per_component"]}
        res["uem_rerun_check"] = {"json": str(rerun_p.relative_to(WS)), "sha256": sha256_file(rerun_p),
                                  "n_comp": len(b), "n_sIoU_diff": sum(1 for k in a if b.get(k) != a[k]),
                                  "dAP": rr["metrics"]["AP"] - uem["metrics"]["AP"]}
    for v in ("raw", "sam"):
        if fl.get(v) is None:
            continue
        r = complementarity(uem, fl[v])
        r["flowclas_thresh_p"] = fl[v]["metrics"]["thresh_p"]
        res["variants"][v] = r
    img_rows, comp_rows = complementarity_tables(uem, fl)
    res["per_component_92"] = comp_rows
    out = WS / args.out_json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({v: {"caught_of_92": r["uem_zero_overlap_caught_by_other"]["all"],
                          "oracle_or_recall50": round(r["recall50_small_oracle_or"], 4),
                          "uem_recall50": round(r["recall50_small_uem"], 4),
                          "flowclas_recall50": round(r["recall50_small_other"], 4)}
                      for v, r in res["variants"].items()}, indent=2))
    # Summary eval keys = FlowCLAS F-raw on this split (documented in the config); latency/VRAM NaN (offline CPU)
    metrics = {**{k: v for k, v in fl["raw"]["metrics"].items() if k not in LAT_KEYS}, **offline_latency_block()}
    for v, r in res["variants"].items():
        a = r["uem_zero_overlap_caught_by_other"]
        for b in (*SMALL_BINS, "all"):
            for k in ("any_overlap", "siou_ge_025", "siou_ge_05"):
                metrics[f"c92_{v}_{b}_{k}"] = float(a[b][k])
        metrics[f"c92_{v}_oracle_or_recall50"] = r["recall50_small_oracle_or"]
        metrics[f"c92_{v}_both_zero"] = float(r["both_zero_overlap"])
        metrics[f"c92_{v}_n_other_zero_overlap"] = float(r["n_other_zero_overlap"])
        metrics[f"c92_{v}_other_zero_caught_by_uem_siou05"] = float(r["other_zero_overlap_caught_by_uem"]["all"]["siou_ge_05"])
    if "uem_rerun_check" in res:
        metrics["uem_rerun_n_sIoU_diff"] = float(res["uem_rerun_check"]["n_sIoU_diff"])
    _forge(args, split=uem["split"], manifest=WS / uem["manifest"], metrics=metrics,
           cfg={"diagnostic": "DIAG-V2-01-complementarity", "uem_parent_sha256": D0_PARENT_SHA256,
                "flowclas_json_sha256": res["flowclas_json_sha256"], "population": "UEM D0 sIoU==0, 50-1024 px (92)",
                "summary_eval_keys": "FlowCLAS F-raw on this split (copied from the E02 run), not a new method",
                "fusion_rule": "none (oracle-OR is an upper bound, descriptive only)"},
           ckpts={**uem_ckpts(), **flowclas_ckpts(with_sam=fl.get("sam") is not None)},
           n_eval=fl["n_evaluated"], n_man=fl["n_manifest"], per_image=img_rows, per_component=comp_rows, out_json=out,
           tags=("group:V2-02-complementarity", "diag:V2-01"))
    return 0


# ---------------------------------------------------------------------------------------------- E05 Fisher
def _cache_pin(cache_dir: Path) -> dict[str, Any]:
    from roadobs.cache_io import load_cache_meta
    meta, _ = load_cache_meta(cache_dir)
    return {"dir": str(cache_dir.relative_to(WS)), "schema": meta["schema"], "cache_key": meta["cache_key"],
            "git_sha": meta["git_sha"], "frames_jsonl_sha256": meta["frames_jsonl_sha256"], "n_frames": meta["n_frames"]}


def e05_config(split: str, flowclas_key: str = "score_raw") -> dict[str, Any]:
    """The registered (hashed) E05 configuration: method definition + pinned inputs. No code sha (git_sha is logged)."""
    man, track, _ = SPLITS[split]
    root = WS / "cache" / "score_maps" / split
    return {
        "experiment_id": "E05" if flowclas_key == "score_raw" else "E05-sam",
        "prereg": "PREREG_V2 §2.2 + §3 slot 3",
        "fusion": "fisher_q_road", "trainable_params": 0,
        "formula": "S(v)=-sum_m log q_m(v); q_m(v)=(1+#{u in R: s_m(u)>=s_m(v)})/(1+|R|)",
        "experts": ["uem.llr", f"flowclas.{flowclas_key}"],
        "road_ref": f"binary_fill_holes(UEM sem_argmax=={ROAD_TRAIN_ID}); lower half if |R|<{MIN_ROAD_PX}",
        "split": split, "track": track, "manifest": man, "manifest_sha256": sha256_file(WS / man),
        "uem_cache": _cache_pin(root / UEM_CACHE_TAG), "flowclas_cache": _cache_pin(root / FLOWCLAS_CACHE_TAG),
        "regime_a": "official SMIYC best-pixel-F1 thresh_p of the same run",
        "regime_b": "thresh_p frozen on TRAIN-CAL (PREREG §4) - unavailable until TRAIN is built",
        "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED, "block": "seq_id", "ci": 0.95, "stats": list(BOOT_STATS)},
    }


def block_bootstrap_ci(res: Any, stat: str, *, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, float]:
    """One-sample sequence-block bootstrap (same resampling scheme as the frozen paired_block_bootstrap)."""
    import smiyc_wrapper as sw

    off = sw.load_official()
    blocks: dict[str, list[int]] = {}
    for i, f in enumerate(res.frames):
        blocks.setdefault(f.seq_id, []).append(i)
    bl = [np.asarray(v, dtype=np.int64) for v in blocks.values()]
    rng = np.random.default_rng(seed)
    vals = np.full(n_boot, np.nan)
    for r in range(n_boot):
        idx = np.concatenate([bl[k] for k in rng.integers(0, len(bl), size=len(bl))])
        vals[r] = sw.compute_statistic(stat, [res.frames[i] for i in idx], off)
    v = vals[np.isfinite(vals)]
    if v.size == 0:
        return {"lo": float("nan"), "hi": float("nan"), "n_valid": 0.0}
    lo, hi = np.quantile(v, [0.025, 0.975])
    return {"lo": float(lo), "hi": float(hi), "n_valid": float(v.size)}


def cmd_fisher(args: argparse.Namespace) -> int:
    import smiyc_wrapper as sw
    from roadobs.cache_io import load_cache_meta, npz_sha_verified_count, read_cached_frame
    from roadobs.governance import require_registered, tier_of
    from roadobs.manifest_io import iter_entries_items, load_label_verified, read_manifest_verified

    split = args.split
    if split not in SPLITS:
        raise SystemExit(f"unknown split {split!r}; known: {sorted(SPLITS)}")
    man_rel, track, short = SPLITS[split]
    _refuse_forbidden(split, man_rel)
    if tier_of(split) == "CONFIRM" and split.startswith("LaF") and args.flowclas_key != "score_raw":
        raise SystemExit("LaF-229 CONFIRM budget: only E05 (score_raw) may be evaluated on LaF")
    cfg = e05_config(split, args.flowclas_key)
    gov = require_registered(split, cfg)  # CONFIRM -> committed registry entry with this exact hash, else refuse
    print(f"[diag_v2_01] governance: {gov}", flush=True)
    man_p = WS / man_rel
    # audit #74 corr. 4: ONE read; SHA of the parsed bytes == the registered config's manifest_sha256; entries
    # (seq_id = bootstrap blocks) built from the same bytes
    raw, entries, man_sha = read_manifest_verified(man_p, cfg["manifest_sha256"])
    caches = {}
    for name, pin in (("uem", cfg["uem_cache"]), ("flowclas", cfg["flowclas_cache"])):
        d = WS / pin["dir"]
        meta, recs = load_cache_meta(d, expected_cache_key=pin["cache_key"], expected_git_sha=pin["git_sha"],
                                     expected_frames_sha256=pin["frames_jsonl_sha256"])
        if Path(meta["manifest"]).name != man_p.name or meta["n_frames"] != len(entries):
            raise SystemExit(f"{name} cache {d} does not cover {man_rel} ({meta['manifest']}, {meta['n_frames']})")
        caches[name] = (d, recs)
    big = len(entries) > 100
    mk = lambda: sw.SMIYCEvaluator(entries, sw.EvalConfig(track=track, exact_pixel_metrics=not big,  # noqa: E731
                                                          spill_dir="/tmp" if big else None))
    evs = {"E05": mk(), "uem": mk(), "flowclas": mk()}
    n_fb, t_fuse = 0, []
    sat = {"pos": 0, "neg": 0, "n_pos": 0, "n_neg": 0, "pos_any_expert": 0}
    for e, item in iter_entries_items(raw, entries):  # strict zip + image_id check (audit #74 corr. 4)
        fu = read_cached_frame(caches["uem"][0], caches["uem"][1][e.image_id])
        ff = read_cached_frame(caches["flowclas"][0], caches["flowclas"][1][e.image_id])
        if fu["llr"].shape != ff[args.flowclas_key].shape:
            raise SystemExit(f"{e.image_id}: shape {fu['llr'].shape} vs {ff[args.flowclas_key].shape}")
        lbl = load_label_verified(item, raw.get("label_remap", {}), WS)  # one read, label_sha256 mandatory
        t0 = time.perf_counter()
        ref, fb = road_reference(fu["sem_argmax"])
        n_fb += int(fb)
        s = fisher_score([fu["llr"].astype(np.float32), ff[args.flowclas_key].astype(np.float32)], ref)
        t_fuse.append((time.perf_counter() - t0) * 1000.0)
        assert np.isfinite(s).all()
        # descriptive only: pixels scoring >= every road pixel in BOTH experts all tie at the Fisher maximum
        n_r = int(ref.sum())
        top = s >= np.float32(2.0 * np.log1p(n_r)) - np.float32(1e-3)
        any_top = (fu["llr"] >= fu["llr"][ref].max()) | (ff[args.flowclas_key] >= ff[args.flowclas_key][ref].max())
        pos, neg = lbl == 1, lbl == 0
        sat["pos"] += int((top & pos).sum()); sat["neg"] += int((top & neg).sum())
        sat["pos_any_expert"] += int((any_top & pos).sum())
        sat["n_pos"] += int(pos.sum()); sat["n_neg"] += int(neg.sum())
        evs["E05"].add(e.image_id, s, lbl)
        evs["uem"].add(e.image_id, fu["llr"].astype(np.float32), lbl)
        evs["flowclas"].add(e.image_id, ff[args.flowclas_key].astype(np.float32), lbl)
    results = {k: ev.finalize() for k, ev in evs.items()}
    for k, r in results.items():
        assert r.n_evaluated == len(entries) == r.n_manifest, k

    # cache fidelity: experts re-evaluated from the FP16 cache must reproduce their original runs exactly
    fid: dict[str, Any] = {}
    orig = {"uem": WS / f"results/exp/V2-03-uem-{short}-fp32-cache.json", "flowclas": WS / f"results/v2/flowclas_{short}.json"}
    for k, p in orig.items():
        o = json.loads(p.read_text(encoding="utf-8"))
        om = o["metrics"] if k == "uem" else o["raw" if args.flowclas_key == "score_raw" else "sam"]["metrics"]
        d = {m: results[k].metrics[m] - om[m] for m in ("AP", "f1_mean", "sIoU_gt", "PPV", "fp_per_frame")}
        fid[k] = {"json": str(p.relative_to(WS)), "sha256": sha256_file(p), "max_abs_diff": max(abs(x) for x in d.values()),
                  "diffs": d}
        if fid[k]["max_abs_diff"] > 1e-9:
            raise SystemExit(f"cache fidelity FAILED for {k}: {d}")

    # IC95 (sequence blocks): one-sample for E05 + paired E05 - expert (frozen evaluator's paired_block_bootstrap)
    off_stats: dict[str, Any] = {}
    for st in BOOT_STATS:
        off_stats[st] = {"E05": block_bootstrap_ci(results["E05"], st)}
        for k in ("uem", "flowclas"):
            try:
                b = sw.paired_block_bootstrap(results[k], results["E05"], st, n_boot=N_BOOT, seed=BOOT_SEED)
                off_stats[st][f"E05_minus_{k}"] = {"delta": b.delta, "lo": b.ci_low, "hi": b.ci_high,
                                                    "p_delta_le_0": b.p_delta_le_0, "n_valid": b.n_valid,
                                                    "n_sequences": b.n_sequences}
            except (ValueError, KeyError) as ex:
                off_stats[st][f"E05_minus_{k}"] = {"error": str(ex)[:200]}
    best = max(("uem", "flowclas"), key=lambda k: results[k].metrics["f1_mean"])
    m_e, m_b = results["E05"].metrics, results[best].metrics
    promo = {"best_single_expert_by_f1": best,
             "d_f1_mean_pp": 100 * (m_e["f1_mean"] - m_b["f1_mean"]),
             "d_recall_50_256_pp": 100 * (m_e["recall_bin_50_256"] - m_b["recall_bin_50_256"]),
             "d_AP_pp": 100 * (m_e["AP"] - m_b["AP"]), "d_fp_per_frame": m_e["fp_per_frame"] - m_b["fp_per_frame"]}

    payload = results["E05"].forge_payload()
    metrics = {**dict(payload["metrics"]), **offline_latency_block()}
    metrics["n_road_fallback"] = float(n_fb)
    metrics["sat_frac_pos_both"] = sat["pos"] / max(sat["n_pos"], 1)
    metrics["sat_frac_neg_both"] = sat["neg"] / max(sat["n_neg"], 1)
    metrics["sat_frac_pos_any"] = sat["pos_any_expert"] / max(sat["n_pos"], 1)
    metrics["fusion_cpu_ms_p50"] = float(np.percentile(t_fuse, 50))
    metrics["n_npz_sha_verified_at_read"] = float(npz_sha_verified_count())  # audit #68 corr. 2
    for k in ("uem", "flowclas"):
        for m in ("AP", "f1_mean", "recall_bin_50_256", "fp_per_frame", "FPR95"):
            metrics[f"{k}_{m}"] = results[k].metrics[m]
    for st, d in off_stats.items():
        metrics[f"ci95_lo_{st}"], metrics[f"ci95_hi_{st}"] = d["E05"]["lo"], d["E05"]["hi"]
        for k in ("uem", "flowclas"):
            b = d[f"E05_minus_{k}"]
            if "delta" in b:
                metrics[f"d_vs_{k}_{st}"], metrics[f"d_vs_{k}_{st}_lo"], metrics[f"d_vs_{k}_{st}_hi"] = b["delta"], b["lo"], b["hi"]
    for k, v in promo.items():
        if isinstance(v, float):
            metrics[f"promo_{k}"] = v
    metrics = {k: (float("nan") if isinstance(v, float) and not np.isfinite(v) else v) for k, v in metrics.items()}
    out = WS / args.out_json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": split, "tier": gov["tier"], "governance": gov, "config": cfg,
                               "config_sha256": gov["config_sha256"], "n_evaluated": payload["n_evaluated"],
                               "n_manifest": payload["n_manifest"], "metrics": metrics, "bootstrap": off_stats,
                               "promotion_vs_best_expert": promo, "cache_fidelity": fid,
                               "regime_b": {"status": "unavailable", "reason": "TRAIN-CAL not built: Cityscapes train "
                                            "absent from data/ (only val); COCO train2017 absent"},
                               "per_image": payload["per_image"], "per_component": payload["per_component"]},
                              indent=2) + "\n", encoding="utf-8")
    show = ("AP", "FPR95", "f1_mean", "recall_bin_50_256", "recall_bin_256_1024", "fp_per_frame", "n_road_fallback",
            "sat_frac_pos_both", "sat_frac_neg_both", "sat_frac_pos_any",
            "uem_f1_mean", "flowclas_f1_mean", "uem_AP", "flowclas_AP")
    print(json.dumps({k: round(metrics[k], 4) for k in show if k in metrics}, indent=2))
    print(json.dumps({"bootstrap_f1": off_stats["f1_mean"], "promotion": promo}, indent=1, default=str))
    _forge(args, split=split, manifest=man_p, metrics=metrics,
           cfg={**{k: v for k, v in cfg.items() if k not in ("split",)}, "config_sha256": gov["config_sha256"],
                "governance": gov, "cache_fidelity_max_abs_diff": max(f["max_abs_diff"] for f in fid.values())},
           ckpts={**uem_ckpts(), **flowclas_ckpts(with_sam=args.flowclas_key == "score_sam")},
           n_eval=payload["n_evaluated"], n_man=payload["n_manifest"], per_image=payload["per_image"],
           per_component=payload["per_component"], out_json=out,
           tags=("group:V2-02-complementarity", f"exp:{cfg['experiment_id']}", "fusion:fisher"))
    return 0


# ---------------------------------------------------------------------------------------------- self-test
def self_test() -> int:
    rng = np.random.default_rng(0)
    n_ok = 0
    # 1) q_rank == brute force (incl. ties, values outside R)
    s = np.round(rng.normal(size=(17, 23)), 1)
    ref = rng.random((17, 23)) < 0.6
    q = q_rank(s, ref)
    r_vals = s[ref]
    brute = np.array([(1 + np.sum(r_vals >= v)) / (1 + r_vals.size) for v in s.ravel()]).reshape(s.shape)
    assert np.allclose(q, brute), "q_rank != brute force"; n_ok += 1
    assert (q > 0).all() and (q <= 1).all(); n_ok += 1
    # 2) Fisher: invariant to strictly monotone per-expert transforms (rank-based)
    a, b = rng.normal(size=(20, 30)), rng.normal(size=(20, 30))
    ref = np.ones((20, 30), bool)
    assert np.allclose(fisher_score([a, b], ref), fisher_score([np.exp(a), 3 * b + 7], ref), atol=1e-5); n_ok += 1
    # 3) the top-scoring pixel in both experts gets the max fused score
    a[3, 4] = b[3, 4] = 100.0
    f = fisher_score([a, b], ref)
    assert np.unravel_index(np.argmax(f), f.shape) == (3, 4); n_ok += 1
    # 4) road reference: holes filled; lower-half fallback
    sem = np.full((40, 50), 5, np.uint8); sem[10:35, 5:45] = 0; sem[20:24, 20:24] = 13  # obstacle hole in road
    r, fb = road_reference(sem)
    assert not fb and r[21, 21] and r.sum() == 25 * 40; n_ok += 1
    r2, fb2 = road_reference(np.full((40, 50), 5, np.uint8))
    assert fb2 and r2[20:].all() and not r2[:20].any(); n_ok += 1
    # 5) complementarity counting on a toy pair
    def comp(img, i, area, b, siou, seq="s0"):
        return {"image_id": img, "comp_idx": i, "area_px": area, "area_bin": b, "sIoU": siou, "seq_id": seq}
    uem = {"per_component": [comp("a", 0, 100, "50_256", 0.0), comp("a", 1, 500, "256_1024", 0.0, "s1"),
                             comp("b", 0, 80, "50_256", 0.7), comp("b", 1, 5000, "4096_inf", 0.0)]}
    oth = {"per_component": [comp("a", 0, 100, "50_256", 0.6), comp("a", 1, 500, "256_1024", 0.1, "s1"),
                             comp("b", 0, 80, "50_256", 0.0), comp("b", 1, 5000, "4096_inf", 0.9)]}
    c = complementarity(uem, oth, expect_zero=2)
    al = c["uem_zero_overlap_caught_by_other"]["all"]
    assert (al["n"], al["any_overlap"], al["siou_ge_025"], al["siou_ge_05"], al["n_seq"]) == (2, 2, 1, 1, 2); n_ok += 1
    assert c["other_zero_overlap_caught_by_uem"]["all"]["siou_ge_05"] == 1 and c["both_zero_overlap"] == 0; n_ok += 1
    assert abs(c["recall50_small_oracle_or"] - 2 / 3) < 1e-12 and abs(c["recall50_small_uem"] - 1 / 3) < 1e-12; n_ok += 1
    # 6) refusals: expected-count mismatch, GT mismatch, forbidden splits
    for bad in (lambda: complementarity(uem, oth, expect_zero=92),
                lambda: complementarity(uem, {"per_component": [dict(x, area_px=x["area_px"] + 1) for x in oth["per_component"]]}, expect_zero=2),
                lambda: _refuse_forbidden("manifests/holdout.json"), lambda: _refuse_forbidden("cache/score_maps/SOS")):
        try:
            bad()
        except (ValueError, SystemExit):
            n_ok += 1
        else:
            raise AssertionError("refusal not raised")
    # 7) pinned D0 parent reproduces exactly 92 zero-overlap small comps (64 + 28)
    d0 = json.loads((WS / D0_PARENT).read_text(encoding="utf-8"))
    assert sha256_file(WS / D0_PARENT) == D0_PARENT_SHA256
    z = [x for x in d0["per_component"] if x["area_bin"] in SMALL_BINS and x["sIoU"] == 0.0]
    assert len(z) == 92 and sum(x["area_bin"] == "50_256" for x in z) == 64; n_ok += 1
    assert complementarity(d0, d0)["uem_zero_overlap_caught_by_other"]["all"]["any_overlap"] == 0; n_ok += 1
    # 8) complementarity tables: one row per frame, one per zero-overlap comp
    fl_toy = {"raw": oth, "sam": oth}
    uem_t = dict(uem, per_image=[{"image_id": "a", "seq_id": "s0"}, {"image_id": "b", "seq_id": "s0"}])
    ir, cr = complementarity_tables(uem_t, fl_toy)
    assert len(ir) == 2 and len(cr) == 2 and ir[0]["n_uem_zero_small"] == 2 and ir[0]["n_caught_raw_siou05"] == 1; n_ok += 1
    # 9) FULL stage=exp Forge contract path (mode=disabled = wandb no-op, every ForgeRun check still runs)
    import tempfile

    import roadobs.tracking as tr
    from roadobs.tracking import REQUIRED_EVAL_SUMMARY_KEYS, ContractError

    orig_gs = tr.git_state
    tr.git_state = lambda repo=WS: ("f" * 40, False)  # noqa: E731 - simulate the clean worker tree
    try:
        with tempfile.TemporaryDirectory() as td:
            ck = {"a": Path(td) / "a.ckpt"}
            ck["a"].write_bytes(b"ckpt")
            outj = Path(td) / "o.json"
            outj.write_text("{}", encoding="utf-8")
            ns = argparse.Namespace(stage="exp", mode="disabled", task_id="DIAG-selftest", clean_wait_min=0.0)
            good_m = {**{k: 0.5 for k in REQUIRED_EVAL_SUMMARY_KEYS}, **offline_latency_block()}
            kw = dict(split="RA-classic-60", manifest=WS / "manifests/road_anomaly_60.json",
                      cfg={"t": 1, "manifest_sha256": "x", "split": "y", "git_sha": "z"}, n_eval=2,
                      n_man=2, per_component=[], out_json=outj, tags=("selftest",))
            rows2 = [{"image_id": "a", "seq_id": "s"}, {"image_id": "b", "seq_id": "s"}]
            _forge(ns, metrics=good_m, ckpts=ck, per_image=rows2, **kw); n_ok += 1
            for bad_kw in ({"metrics": good_m, "ckpts": {}, "per_image": rows2},                       # no ckpts
                           {"metrics": good_m, "ckpts": ck, "per_image": rows2[:1]},                   # rows != n
                           {"metrics": {k: v for k, v in good_m.items() if k not in LAT_KEYS}, "ckpts": ck,
                            "per_image": rows2}):                                                     # no lat keys
                try:
                    _forge(ns, **bad_kw, **kw)
                except (ValueError, ContractError):
                    n_ok += 1
                else:
                    raise AssertionError("bad Forge payload was not refused")
    finally:
        tr.git_state = orig_gs
    # 10) E05 config is deterministic and pins both caches (needs the iter-#57 caches; skipped if absent)
    if (WS / "cache/score_maps/SMIYC-AT-val-10" / UEM_CACHE_TAG / "cache_meta.json").exists():
        from roadobs.governance import config_sha256
        c1, c2 = e05_config("SMIYC-AT-val-10"), e05_config("SMIYC-AT-val-10")
        assert config_sha256(c1) == config_sha256(c2) and len(c1["uem_cache"]["git_sha"]) == 40; n_ok += 1
    print(json.dumps({"diag_v2_01_self_test": "PASS", "checks": n_ok}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("complementarity", "fisher"):
        p = sub.add_parser(name)
        p.add_argument("--task-id", required=True)
        p.add_argument("--out-json", type=Path, required=True)
        p.add_argument("--stage", default="exp", choices=("smoke", "debug", "exp"))
        p.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
        p.add_argument("--clean-wait-min", type=float, default=5.0)
        if name == "complementarity":
            p.add_argument("--flowclas-json", type=Path, default=Path("results/v2/flowclas_laf229.json"))
        else:
            p.add_argument("--split", required=True, choices=sorted(SPLITS))
            p.add_argument("--flowclas-key", default="score_raw", choices=("score_raw", "score_sam"))
            p.add_argument("--print-config-hash", action="store_true",
                           help="print the E05 config + sha256 to register (no evaluation)")
    args = ap.parse_args()
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    if args.self_test:
        return self_test()
    if args.cmd == "complementarity":
        return cmd_complementarity(args)
    if args.cmd == "fisher":
        if args.print_config_hash:
            from roadobs.governance import config_sha256
            c = e05_config(args.split, args.flowclas_key)
            print(json.dumps({"config": c, "config_sha256": config_sha256(c)}, indent=2))
            return 0
        return cmd_fisher(args)
    ap.error("choose --self-test or a subcommand")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
