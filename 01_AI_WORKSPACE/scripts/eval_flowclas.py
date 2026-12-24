#!/usr/bin/env python3
"""Evaluate FlowCLAS (WACV 2026) F-raw & F-official (+SAM 2.1) with official SMIYC metrics, DEC-008 FP16 cache, and Forge.

Run inside ``.venv-flowclas/bin/python`` through ``scripts/gpu_queue_runner.py`` (single GPU process).
Air-gapped worker subprocess (``install_network_guard`` on, ``WANDB_MODE=disabled``) computes inference, official
SMIYC metrics, and optional compressed FP16 ROI score cache; online parent logs clean summary + tables to CoreWeave Forge.
"""

from __future__ import annotations

import argparse
import json
import math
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


def _ws_path(p: Path) -> Path:
    return p if p.is_absolute() else WS / p


def governance_config(split: str, args: argparse.Namespace) -> dict[str, Any]:
    """Canonical config hashed by governance.require_registered."""
    return {"experiment_id": "FlowCLAS-eval", "model": "flowclas_city_v1", "split": split, "track": args.track,
            "subset": f"first_{args.limit}_of_manifest" if args.limit is not None else "full",
            "use_sam": bool(args.use_sam),
            "sam_points_per_side": args.sam_points_per_side if args.use_sam else None,
            "sam_points_per_batch": args.sam_points_per_batch if args.use_sam else None,
            "exact_pixel": bool(args.exact_pixel)}


def _worker_run(args: argparse.Namespace) -> int:
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    sys.dont_write_bytecode = True

    import torch
    import smiyc_wrapper as sw
    from eval_uem_dd import load_label, sha256_file
    from roadobs.cache_io import ScoreCacheWriter, compute_cache_key
    from roadobs.inference.flowclas import CKPT_SHA256, FlowCLASRunner
    from roadobs.inference.uem_dd import read_image_rgb
    from roadobs.governance import require_registered, tier_of
    from roadobs.tracking import git_state

    manifest_path = _ws_path(args.manifest)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = raw["items"]
    if args.limit is not None:
        items = items[: args.limit]
    remap = raw.get("label_remap", {})
    split_name = raw["split"]
    manifest_sha = sha256_file(manifest_path)
    # audit #59: FINAL refused, CONFIRM (LaF / SMIYC) only with a prospective registry entry committed at HEAD
    gov = require_registered(split_name, governance_config(split_name, args),
                             manifest_path=manifest_path)  # audit #61 corr. 2: manifest SHA + FINAL items first
    print(f"[eval_flowclas] governance: {json.dumps(gov, sort_keys=True)}", flush=True)

    git_sha, git_dirty = git_state(WS)
    runner = FlowCLASRunner.load(
        "cuda",
        use_sam=args.use_sam,
        sam_points_per_side=args.sam_points_per_side,
        sam_points_per_batch=args.sam_points_per_batch,
        apply_budget=True,
    )

    manifest_entries = [sw.ManifestEntry(it["image_id"], it["seq_id"]) for it in items]
    spill = "/tmp" if len(manifest_entries) > 100 else None
    ev_raw = sw.SMIYCEvaluator(
        manifest_entries,
        sw.EvalConfig(track=args.track, exact_pixel_metrics=args.exact_pixel, spill_dir=spill),
    )
    ev_sam = (
        sw.SMIYCEvaluator(
            manifest_entries,
            sw.EvalConfig(track=args.track, exact_pixel_metrics=args.exact_pixel, spill_dir=spill),
        )
        if args.use_sam
        else None
    )

    cache_writer = None
    if args.save_cache:
        runner_sha = sha256_file(WS / "src/roadobs/inference/flowclas.py")
        ckey = compute_cache_key(
            model_name="flowclas_city_v1",
            ckpt_sha256={k: v for k, v in CKPT_SHA256.items() if args.use_sam or k != "sam2.1_hiera_large.pt"},
            manifest_sha256=manifest_sha,
            preproc_spec={"divisor": 14, "pad_value": 0, "norm": "IMAGENET", "use_sam": args.use_sam,
                          "sam_points_per_side": args.sam_points_per_side if args.use_sam else None,
                          "sam_points_per_batch": args.sam_points_per_batch if args.use_sam else None,
                          "sam2_build_cuda": 0},
            runner_code_sha256=runner_sha,
            extra={"limit": args.limit},
            git_sha=git_sha,
        )
        cache_tag = args.cache_tag or ("flowclas_official_sam" if args.use_sam else "flowclas_raw")
        cache_writer = ScoreCacheWriter(
            split=split_name,
            tag=cache_tag,
            cache_key=ckey,
            manifest_path=str(manifest_path.relative_to(WS)),
            git_sha=git_sha,
            git_dirty=git_dirty,
            meta={"runner_code_sha256": runner_sha, "use_sam": args.use_sam},
        )

    torch.cuda.reset_peak_memory_stats()
    lat_ms_list: list[float] = []
    lat_raw_ms_list: list[float] = []
    peak_alloc = peak_reserved = raw_peak_alloc = 0.0
    sam_weights_bytes = 0.0
    if runner.mask_generator is not None:
        sam_weights_bytes = float(sum(p.numel() * p.element_size() for p in runner.mask_generator.predictor.model.parameters()))
    per_image_extra: list[dict[str, Any]] = []
    t_start = time.time()

    for idx, it in enumerate(items, 1):
        ip, lp = WS / it["image"], WS / it["label"]
        if sha256_file(ip) != it["sha256"] or sha256_file(lp) != it["label_sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on {it['image_id']}")
        img = read_image_rgb(ip)
        lbl = load_label(lp, remap)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tim: dict[str, float] = {}
        t0 = time.perf_counter()
        out = runner.score(img, run_sam=args.use_sam, return_sem_argmax=True, timing=tim)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        lat_ms = (t1 - t0) * 1000.0
        lat_raw_ms = (tim["raw_end"] - t0) * 1000.0
        lat_ms_list.append(lat_ms)
        lat_raw_ms_list.append(lat_raw_ms)
        peak_alloc = max(peak_alloc, float(torch.cuda.max_memory_allocated()))
        peak_reserved = max(peak_reserved, float(torch.cuda.max_memory_reserved()))
        raw_peak_alloc = max(raw_peak_alloc, tim["raw_peak_alloc"])

        s_raw = out.score_raw.detach().float().cpu().numpy()
        s_nlp = out.neg_log_p.detach().float().cpu().numpy()
        s_sam = out.score_sam.detach().float().cpu().numpy() if out.score_sam is not None else None
        road_pred = (out.sem_argmax.detach().cpu().numpy() == 0) if out.sem_argmax is not None else None

        ev_raw.add(it["image_id"], s_raw, lbl)
        if ev_sam is not None and s_sam is not None:
            ev_sam.add(it["image_id"], s_sam, lbl)

        if cache_writer is not None:
            arrs: dict[str, np.ndarray] = {"score_raw": s_raw, "neg_log_p": s_nlp}
            if s_sam is not None:
                arrs["score_sam"] = s_sam
            if road_pred is not None:
                arrs["road_pred"] = road_pred
            cache_writer.write_frame(it["image_id"], arrs, extra={"lat_ms": round(lat_ms, 2), "n_sam_masks": out.n_sam_masks})

        per_image_extra.append({
            "image_id": it["image_id"],
            "seq_id": it["seq_id"],
            "hw": [int(img.shape[0]), int(img.shape[1])],
            "padded_hw": list(out.padded_hw),
            "lat_ms": round(lat_ms, 2),
            "lat_raw_ms": round(lat_raw_ms, 2),
            "n_sam_masks": out.n_sam_masks,
            "pred_road_px": int(road_pred.sum()) if road_pred is not None else -1,
        })
        print(
            f"[flowclas {split_name}] {idx}/{len(items)} {it['image_id']} "
            f"lat={lat_ms/1000:.2f}s sam_masks={out.n_sam_masks} elapsed={(time.time()-t_start)/60:.1f}min",
            flush=True,
        )

    cache_meta_rel = None
    if cache_writer is not None:
        cp = cache_writer.finalize()
        cache_meta_rel = str(cp.relative_to(WS))

    res_raw = ev_raw.finalize()
    p_raw = res_raw.forge_payload()
    res_sam = ev_sam.finalize() if ev_sam is not None else None
    p_sam = res_sam.forge_payload() if res_sam is not None else None
    lat_arr = np.asarray(lat_ms_list, dtype=np.float64)
    lat_raw = np.asarray(lat_raw_ms_list, dtype=np.float64)
    payload = {
        "split": split_name,
        "track": args.track,
        "manifest": str(manifest_path.relative_to(WS)),
        "manifest_sha256": manifest_sha,
        "n_evaluated": p_raw["n_evaluated"],
        "n_manifest": p_raw["n_manifest"],
        "n_manifest_full": len(raw["items"]),  # audit #61 corr. 3: subset scope travels with the JSON
        "limit": args.limit,
        "use_sam": args.use_sam,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "queue_job": os.environ.get("ROADOBS_JOB_ID"),
        "wall_s": round(time.time() - t_start, 2),
        "tier": tier_of(split_name),
        "governance": gov,
        "lat_p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "lat_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "vram_peak_alloc_gib": round(peak_alloc / 2**30, 3),
        "vram_peak_reserved_gib": round(peak_reserved / 2**30, 3),
        # audit #57 obs. 4: F-raw stage measured separately (sync before SAM). With SAM loaded, SAM 2.1 weights stay
        # resident during the raw stage (alloc = upper bound) and the caching allocator's reserved pool is shared, so
        # raw reserved is not separable in-process (NaN) -> a no-SAM run gives clean F-raw VRAM.
        "raw_lat_p50_ms": round(float(np.percentile(lat_raw, 50)), 2),
        "raw_lat_p95_ms": round(float(np.percentile(lat_raw, 95)), 2),
        "raw_vram_peak_alloc_gib": round(raw_peak_alloc / 2**30, 3),
        "raw_vram_peak_reserved_gib": round(peak_reserved / 2**30, 3) if not args.use_sam else float("nan"),
        "raw_vram_scope": "sam2_weights_resident" if args.use_sam else "clean_no_sam",
        "sam_weights_gib": round(sam_weights_bytes / 2**30, 3),
        "cache_meta": cache_meta_rel,
        "provenance_runner": runner.provenance,
        "raw": {
            "metrics": p_raw["metrics"],
            "per_image": p_raw["per_image"],
            "per_component": p_raw["per_component"],
            "allow_nan_keys": sorted(p_raw.get("allow_nan_keys", ())),
        },
        "sam": (
            {
                "metrics": p_sam["metrics"],
                "per_image": p_sam["per_image"],
                "per_component": p_sam["per_component"],
                "allow_nan_keys": sorted(p_sam.get("allow_nan_keys", ())),
            }
            if p_sam is not None
            else None
        ),
        "per_image_extra": per_image_extra,
    }
    args.worker_out.parent.mkdir(parents=True, exist_ok=True)
    args.worker_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary = {
        "split": split_name,
        "raw_AP": round(res_raw.metrics["AP"], 4),
        "raw_FPR95": round(res_raw.metrics["FPR95"], 4),
        "raw_f1_mean": round(res_raw.metrics["f1_mean"], 4),
        "sam_AP": round(res_sam.metrics["AP"], 4) if res_sam else None,
        "sam_FPR95": round(res_sam.metrics["FPR95"], 4) if res_sam else None,
        "sam_f1_mean": round(res_sam.metrics["f1_mean"], 4) if res_sam else None,
        "vram_alloc_gib": payload["vram_peak_alloc_gib"],
        "lat_p50_ms": payload["lat_p50_ms"],
        "cache_meta": cache_meta_rel,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def _log_variant_to_forge(data: dict[str, Any], variant_key: str, args: argparse.Namespace, out_json: Path) -> None:
    from roadobs.inference.flowclas import CKPT_DIR
    from roadobs.tracking import ForgeRun, collect_provenance

    from roadobs.governance import tier_tags

    block = data[variant_key]
    assert block is not None
    if "manifest" in data and _ws_path(Path(data["manifest"])).resolve() != _ws_path(args.manifest).resolve():
        raise SystemExit(f"--manifest {args.manifest} != worker manifest {data['manifest']} (audit #61 corr. 3)")
    metrics = dict(block["metrics"])
    allow_nan = set(block.get("allow_nan_keys", ()))
    if variant_key == "raw" and "raw_lat_p50_ms" in data:
        lat_scope = "raw_stage_" + data["raw_vram_scope"]
        for k in ("lat_p50_ms", "lat_p95_ms", "vram_peak_alloc_gib", "vram_peak_reserved_gib"):
            metrics[k] = data["raw_" + k]
            if isinstance(metrics[k], float) and math.isnan(metrics[k]):
                allow_nan.add(k)
    else:
        # legacy (pre-#58) JSON: one timer around raw+SAM -> an F-raw run inherits SAM latency / VRAM (audit #57)
        lat_scope = "end_to_end_incl_sam" if data.get("use_sam") else "end_to_end_no_sam"
        for k in ("lat_p50_ms", "lat_p95_ms", "vram_peak_alloc_gib", "vram_peak_reserved_gib"):
            metrics[k] = data[k]
    metrics["wall_s"] = data["wall_s"]
    for k, v in metrics.items():
        if k.startswith("n_comp_bin_") and v == 0:
            allow_nan.add("recall_bin_" + k[len("n_comp_bin_"):])

    ckpts = {
        "best_cityscapes": CKPT_DIR / "best_cityscapes.ckpt",
        "rein_dinov2l_city": CKPT_DIR / "rein_dinov2l_city.pth",
        "dinov2_vitl14": CKPT_DIR / "dinov2_vitl14_pretrain.pth",
    }
    if variant_key == "sam":
        ckpts["sam2_1_hiera_l"] = CKPT_DIR / "sam2.1_hiera_large.pt"

    prov = collect_provenance(ckpt_paths=ckpts, manifest_path=_ws_path(args.manifest))
    exp_id = "E03" if variant_key == "sam" else "E02"
    task_id = f"{args.task_id}-{variant_key}"
    cfg = {
        "experiment_id": exp_id,
        "forge_group": args.group,
        "model": "FlowCLAS (WACV 2026)",
        "variant": "F-official (+SAM2.1)" if variant_key == "sam" else "F-raw",
        "track": data["track"],
        "sam2_build_cuda": 0,
        "sam_points_per_side": data["provenance_runner"].get("sam_points_per_side"),
        "sam_points_per_batch": data["provenance_runner"].get("sam_points_per_batch"),
        "cache_meta": data["cache_meta"],
        "worker_git_sha": data["git_sha"],
        "worker_git_dirty": data["git_dirty"],
        "queue_job": data["queue_job"],
        "compute_scope": "end_to_end_gpu",
        "latency_scope": lat_scope,
        "sam_weights_gib": data.get("sam_weights_gib"),
        "trainable_params": 0,
        "best_cityscapes_meta": data["provenance_runner"].get("best_cityscapes_meta"),
    }
    tags = (
        f"group:{args.group}",
        f"exp:{exp_id}",
        "model:flowclas",
        f"variant:{variant_key}",
        "v2:plan",
        *tier_tags(data["split"]),
        *(("subset", "parity-only") if data.get("limit") is not None
          and data["n_manifest"] != data.get("n_manifest_full", data["n_manifest"]) else ()),
        *(("latency-includes-sam",) if lat_scope == "end_to_end_incl_sam" and variant_key == "raw" else ()),
    )
    with ForgeRun(
        stage=args.stage,
        task_id=task_id,
        agent=args.agent,
        split=data["split"],
        prereg_id=args.prereg_id,
        provenance=prov,
        config=cfg,
        mode=args.mode,
        tags=tags,
    ) as run:
        run.log_artifact_file(out_json, name=f"{task_id}-json", artifact_type="eval-result")
        run.finalize(
            n_evaluated=data["n_evaluated"],
            n_manifest=data["n_manifest"],
            metrics=metrics,
            per_image=block["per_image"],
            per_component=block["per_component"],
            allow_nan_keys=sorted(allow_nan),
        )
        print(f"[eval_flowclas] Logged {variant_key} to Forge: run_id={run.run_id} url={run.url}", flush=True)


def _git_dirty_paths() -> list[str]:
    res = subprocess.run(["git", "-C", str(WS), "status", "--porcelain"], capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        return ["<git status failed>"]
    return [ln for ln in res.stdout.splitlines() if ln.strip()]


def _wait_clean_tree(max_wait_min: float, poll_s: float = 30.0) -> None:
    """Block until ``git status --porcelain`` is empty (ForgeRun stage=exp refuses dirty trees).

    Root cause of the 2026-12-23 RA-60 failure: the tree was dirtied *after* the queue's clean-tree check, so the
    end-of-job Forge upload raised ContractError after 25 min of GPU work. The worker's own git state is recorded
    separately (``worker_git_sha`` / ``worker_git_dirty``), so waiting changes nothing about what was computed.
    On timeout we fall through and let ForgeRun raise; ``--upload-only`` re-uploads the saved JSON later.
    """
    t0 = time.time()
    dirty = _git_dirty_paths()
    while dirty and (time.time() - t0) < max_wait_min * 60.0:
        print(f"[eval_flowclas] tree dirty ({len(dirty)} paths, e.g. {dirty[:3]}); waiting for clean tree before "
              f"Forge upload ({(time.time() - t0) / 60:.1f}/{max_wait_min:.0f} min)", flush=True)
        time.sleep(poll_s)
        dirty = _git_dirty_paths()
    if dirty:
        print(f"[eval_flowclas] tree still dirty after {max_wait_min:.0f} min; Forge upload will refuse. "
              f"Re-run with --upload-only on a clean tree.", flush=True)


def _self_test() -> int:
    import tempfile
    from roadobs.tracking import REQUIRED_EVAL_SUMMARY_KEYS

    fake_metrics = {k: 0.5 for k in REQUIRED_EVAL_SUMMARY_KEYS}
    fake_metrics["n_comp_bin_50_256"] = 0.0
    fake_metrics["recall_bin_50_256"] = float("nan")
    fake_block = {
        "metrics": fake_metrics,
        "per_image": [{"image_id": "img0", "seq_id": "s0", "ap_image": 0.5}],
        "per_component": [{"image_id": "img0", "seq_id": "s0", "comp_idx": 0, "area_px": 500, "sIoU": 0.6}],
        "allow_nan_keys": ["recall_bin_50_256"],
    }
    fake_data = {
        "split": "RA-classic",
        "track": "anomaly",
        "n_evaluated": 1,
        "n_manifest": 1,
        "lat_p50_ms": 100.0,
        "lat_p95_ms": 120.0,
        "vram_peak_alloc_gib": 3.5,
        "vram_peak_reserved_gib": 4.0,
        "wall_s": 1.0,
        "cache_meta": None,
        "git_sha": "0000000",
        "git_dirty": False,
        "queue_job": "selftest",
        "provenance_runner": {"best_cityscapes_meta": {"epoch": 284}},
        "raw": fake_block,
        "sam": fake_block,
    }
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "selftest.json"
        out_p.write_text(json.dumps(fake_data), encoding="utf-8")
        ns = argparse.Namespace(
            manifest=Path("manifests/road_anomaly_60.json"),
            task_id="V2-selftest",
            agent="gemini",
            stage="debug",
            prereg_id="PREREG_V2",
            group="V2-01-baselines",
            mode="disabled",
        )
        _log_variant_to_forge(fake_data, "raw", ns, out_p)  # legacy JSON path
        _log_variant_to_forge(fake_data, "sam", ns, out_p)
        new = dict(fake_data, use_sam=True, raw_lat_p50_ms=50.0, raw_lat_p95_ms=60.0, raw_vram_peak_alloc_gib=2.0,
                   raw_vram_peak_reserved_gib=float("nan"), raw_vram_scope="sam2_weights_resident", sam_weights_gib=0.9)
        _log_variant_to_forge(new, "raw", ns, out_p)  # NaN reserved must be allowed, not refused
    print(json.dumps({"eval_flowclas_self_test": "PASS", "variants_tested": ["raw", "sam"]}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--manifest", type=Path, required=False)
    ap.add_argument("--track", choices=("obstacle", "anomaly"), required=False)
    ap.add_argument("--task-id", required=False)
    ap.add_argument("--out-json", type=Path, required=False)
    ap.add_argument("--use-sam", action="store_true")
    ap.add_argument("--sam-points-per-side", type=int, default=32)
    ap.add_argument("--sam-points-per-batch", type=int, default=64)
    ap.add_argument("--save-cache", action="store_true")
    ap.add_argument("--cache-tag", default=None)
    ap.add_argument("--exact-pixel", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--agent", default="gemini")
    ap.add_argument("--stage", default="exp", choices=("smoke", "debug", "exp"))
    ap.add_argument("--prereg-id", default="PREREG_V2")
    ap.add_argument("--group", default="V2-01-baselines")
    ap.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    ap.add_argument("--worker-out", type=Path, default=None)
    ap.add_argument("--upload-only", action="store_true")
    ap.add_argument("--clean-wait-min", type=float, default=90.0,
                    help="stage=exp Forge upload waits up to N min for a clean git tree (the council dirties "
                         "coord/ mid-cycle and commits at cycle end); results JSON is already on disk")
    args = ap.parse_args()

    if args.self_test:
        return _self_test()
    for req in ("manifest", "track", "task_id", "out_json"):
        if getattr(args, req) is None:
            ap.error(f"--{req.replace('_', '-')} is required")

    if args.worker_out is not None:
        return _worker_run(args)

    out_json = _ws_path(args.out_json)
    if not args.upload_only:
        cmd = [
            sys.executable, "-B", str(Path(__file__).resolve()),
            "--manifest", str(args.manifest),
            "--track", args.track,
            "--task-id", args.task_id,
            "--out-json", str(args.out_json),
            "--sam-points-per-side", str(args.sam_points_per_side),
            "--sam-points-per-batch", str(args.sam_points_per_batch),
            "--worker-out", str(out_json),
        ]
        if args.use_sam:
            cmd.append("--use-sam")
        if args.save_cache:
            cmd.append("--save-cache")
        if args.cache_tag:
            cmd += ["--cache-tag", args.cache_tag]
        if args.exact_pixel:
            cmd.append("--exact-pixel")
        if args.limit is not None:
            cmd += ["--limit", str(args.limit)]
        rc = subprocess.run(cmd, cwd=str(WS)).returncode
        if rc != 0 or not out_json.exists():
            return rc or 1

    data = json.loads(out_json.read_text(encoding="utf-8"))
    if args.mode != "disabled" and args.stage == "exp":
        _wait_clean_tree(args.clean_wait_min)
    if args.mode != "disabled":
        _log_variant_to_forge(data, "raw", args, out_json)
        if data.get("sam") is not None:
            _log_variant_to_forge(data, "sam", args, out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
