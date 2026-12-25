#!/usr/bin/env python3
"""Evaluate FlowCLAS (WACV 2026) F-raw & F-official (+SAM 2.1) with official SMIYC metrics, DEC-008 FP16 cache, and Forge.

Run inside ``.venv-flowclas/bin/python`` through ``scripts/gpu_queue_runner.py`` (single GPU process).
Air-gapped worker subprocess (``install_network_guard`` on, ``WANDB_MODE=disabled``) computes inference, official
SMIYC metrics, and optional compressed FP16 ROI score cache; online parent logs clean summary + tables to CoreWeave Forge.

DEC-009 (audit #62 corr. 3): the parent opens the F-raw ForgeRun *before* the worker starts and keeps it open live for
the whole GPU execution (``stats_pid=worker.pid``, ``stats_sampling_interval=5.0``, ``live/*`` per-frame curves);
the F-official (+SAM) run records ``live_session_run_id``. GFLOPs/frame (FlopCounterMode on frame 0, outside the timed
loop) are logged. ``--upload-only`` refuses a JSON whose ``manifest_sha256`` differs from the current manifest file.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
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


GFLOPS_NOTE = ("torch.utils.flop_counter.FlopCounterMode on frame 0 (one extra call, outside the timed loop); aten "
               "matmul/conv/attention FLOPs only - custom CUDA/C++ ops and elementwise ops are not counted")
PROG_RE = re.compile(r"\[flowclas [^\]]*\] (\d+)/(\d+) \S+ lat=([0-9.]+)s sam_masks=(-?\d+)")


def measure_gflops(fn: Any) -> tuple[float, str | None]:
    try:
        from torch.utils.flop_counter import FlopCounterMode

        fc = FlopCounterMode(display=False)
        with fc:
            fn()
        return float(fc.get_total_flops()) / 1e9, None
    except Exception as exc:  # noqa: BLE001 - never abort the evaluation for a FLOP count
        return float("nan"), f"{type(exc).__name__}: {exc}"[:300]


def _sha256(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_upload_json(data: dict[str, Any], args: argparse.Namespace) -> None:
    """Audit #62 corr. 3: a worker / saved JSON is uploaded only for the manifest file it was computed on."""
    cur = _sha256(_ws_path(args.manifest))
    if data.get("manifest_sha256") != cur:
        raise SystemExit(f"manifest SHA-256 in JSON {str(data.get('manifest_sha256'))[:12]} != current "
                         f"{args.manifest} {cur[:12]}: refusing Forge upload")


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
    img0 = read_image_rgb(WS / items[0]["image"])
    with torch.inference_mode():
        gf_raw, gf_raw_err = measure_gflops(lambda: runner.score(img0, run_sam=False))
        gf_sam, gf_sam_err = (measure_gflops(lambda: runner.score(img0, run_sam=True)) if args.use_sam
                              else (float("nan"), "no SAM in this run"))
    print(f"[eval_flowclas] gflops/frame raw={gf_raw:.1f} e2e_sam={gf_sam:.1f}", flush=True)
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
        "gflops_per_frame_raw": gf_raw,
        "gflops_per_frame_sam": gf_sam,
        "gflops_errors": {"raw": gf_raw_err, "sam": gf_sam_err},
        "gflops_note": GFLOPS_NOTE,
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


def _variant_ckpts(variant_key: str) -> dict[str, Path]:
    from roadobs.inference.flowclas import CKPT_DIR

    ckpts = {
        "best_cityscapes": CKPT_DIR / "best_cityscapes.ckpt",
        "rein_dinov2l_city": CKPT_DIR / "rein_dinov2l_city.pth",
        "dinov2_vitl14": CKPT_DIR / "dinov2_vitl14_pretrain.pth",
    }
    if variant_key == "sam":
        ckpts["sam2_1_hiera_l"] = CKPT_DIR / "sam2.1_hiera_large.pt"
    return ckpts


def _log_variant_to_forge(data: dict[str, Any], variant_key: str, args: argparse.Namespace, out_json: Path,
                          live_run: Any = None, session_s: float | None = None, live_run_id: str | None = None,
                          prov_fn: Any = None, forge_init_s: float | None = None) -> str | None:
    """Finalize one variant. ``live_run`` = the ForgeRun already open live around the GPU worker (DEC-009)."""
    from roadobs.tracking import ForgeRun, collect_provenance

    from roadobs.governance import tier_tags

    verify_upload_json(data, args)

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
    gk = "gflops_per_frame_sam" if variant_key == "sam" else "gflops_per_frame_raw"
    gv = data.get(gk)
    metrics["gflops_per_frame"] = float(gv) if isinstance(gv, (int, float)) else float("nan")
    metrics["forge_session_s"] = float(session_s) if session_s is not None else float("nan")
    metrics["forge_init_s"] = float(forge_init_s) if forge_init_s is not None else float("nan")
    ww = data.get("wall_s")
    metrics["session_minus_worker_s"] = (float(session_s) - float(ww) if session_s is not None
                                         and isinstance(ww, (int, float)) else float("nan"))
    for k in ("gflops_per_frame", "forge_session_s", "forge_init_s", "session_minus_worker_s"):
        if math.isnan(metrics[k]):
            allow_nan.add(k)
    for k, v in metrics.items():
        if k.startswith("n_comp_bin_") and v == 0:
            allow_nan.add("recall_bin_" + k[len("n_comp_bin_"):])

    ckpts = _variant_ckpts(variant_key)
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
        "gflops_note": data.get("gflops_note"),
        "gflops_errors": data.get("gflops_errors"),
        "forge_session": ("live for the whole GPU worker (DEC-009, stats_pid=worker.pid)" if live_run is not None
                          else (f"post-worker upload; live telemetry in run {live_run_id}" if live_run_id
                                else "upload-only re-upload of a saved JSON (no live telemetry)")),
        "live_session_run_id": live_run_id,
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
    def fin(run: Any) -> str | None:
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
        return run.run_id

    if live_run is not None:
        try:
            live_run.run.config.update({k: v for k, v in cfg.items()}, allow_val_change=True)
            live_run.run.tags = tuple(dict.fromkeys((*(live_run.run.tags or ()), *tags)))
        except Exception as exc:  # noqa: BLE001 - disabled mode; summary + tables below still carry the result
            print(f"[eval_flowclas] live config update skipped: {exc}", flush=True)
        return fin(live_run)
    prov = (prov_fn or collect_provenance)(ckpt_paths=ckpts, manifest_path=_ws_path(args.manifest))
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
        return fin(run)


def drive_live(args: argparse.Namespace, out_json: Path, cmd: list[str], prov_fn: Any = None) -> int:
    """DEC-009: F-raw ForgeRun opened before the GPU worker starts and kept open live until it is finalized."""
    from roadobs.tracking import collect_provenance

    split = str(json.loads(_ws_path(args.manifest).read_text(encoding="utf-8"))["split"])
    prov = (prov_fn or collect_provenance)(ckpt_paths=_variant_ckpts("raw"), manifest_path=_ws_path(args.manifest))
    out_json.unlink(missing_ok=True)
    # audit #63 corr. 3: the worker (pid -> stats_pid) blocks on stdin until the ForgeRun is initialised ('go');
    # forge_session_s spans 'go' -> finalize, forge_init_s the spawn -> 'go' gap. A worker left blocked by a failed
    # Forge init is killed.
    t_proc = time.time()
    proc = subprocess.Popen(cmd, cwd=str(WS), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        return _drive_live_session(args, out_json, split, prov, proc, t_proc, prov_fn)
    finally:
        if proc.poll() is None:
            proc.kill()


def _drive_live_session(args: argparse.Namespace, out_json: Path, split: str, prov: Any, proc: Any, t_proc: float,
                        prov_fn: Any) -> int:
    from roadobs.governance import tier_tags
    from roadobs.tracking import ForgeRun

    with ForgeRun(stage=args.stage, task_id=f"{args.task_id}-raw", agent=args.agent, split=split,
                  prereg_id=args.prereg_id, provenance=prov,
                  config={"experiment_id": "E02", "forge_group": args.group, "model": "FlowCLAS (WACV 2026)",
                          "variant": "F-raw", "use_sam_in_worker": bool(args.use_sam)},
                  mode=args.mode, tags=(f"group:{args.group}", "forge:live", *tier_tags(split)),
                  stats_pid=proc.pid, stats_sampling_interval=5.0) as run:
        forge_init_s = time.time() - t_proc
        t_session = time.time()
        assert proc.stdin is not None
        try:
            proc.stdin.write("go\n")
            proc.stdin.flush()
            proc.stdin.close()
        except BrokenPipeError:
            pass
        print(f"[eval_flowclas] ForgeRun initialised in {forge_init_s:.1f} s; worker released ('go')", flush=True)
        if args.mode != "disabled":
            try:
                run.run.define_metric("live/frames_done")
                run.run.define_metric("live/*", step_metric="live/frames_done")
            except Exception:  # noqa: BLE001
                pass
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            m = PROG_RE.search(line)
            if m:
                i, n = int(m.group(1)), int(m.group(2))
                run.log({"live/frames_done": i, "live/progress_pct": round(100.0 * i / max(n, 1), 2),
                         "live/last_lat_s": float(m.group(3)), "live/sam_masks": int(m.group(4))})
        rc = proc.wait()
        if rc != 0 or not out_json.exists():
            raise RuntimeError(f"eval_flowclas worker exited with code {rc} (no result JSON)")
        data = json.loads(out_json.read_text(encoding="utf-8"))
        raw_id = _log_variant_to_forge(data, "raw", args, out_json, live_run=run, session_s=time.time() - t_session,
                                       forge_init_s=forge_init_s)
    if data.get("sam") is not None:
        # audit #64 corr. 2: the SAM ForgeRun is opened hours after the queue's clean-tree check; a council commit
        # cycle can dirty the tree meanwhile and ForgeRun(stage=exp) would raise ContractError (2026-12-23 incident).
        if args.stage not in ("smoke", "debug"):
            _wait_clean_tree(args.clean_wait_min)
        try:
            _log_variant_to_forge(data, "sam", args, out_json, live_run_id=raw_id, prov_fn=prov_fn)
        except Exception:
            print(f"[eval_flowclas] F-raw is already on Forge ({raw_id}); the SAM upload failed. Recover with: "
                  f"{shlex.join(sam_recovery_cmd(args, out_json, raw_id))}", flush=True)
            raise
    return 0


def sam_recovery_cmd(args: argparse.Namespace, out_json: Path, raw_id: str | None) -> list[str]:
    """audit #65 corr. 2: the printed recovery keeps the live-session link (``--live-run-id``) and every flag that
    shapes the Forge run (``--prereg-id``, ``--mode``, ``--stage``, ``--group``, ``--agent``)."""
    cmd = ["PYTHONPATH=src:eval:scripts", ".venv-flowclas/bin/python", "-B", "scripts/eval_flowclas.py",
           "--upload-only", "--upload-variant", "sam", "--manifest", str(args.manifest), "--track", str(args.track),
           "--task-id", str(args.task_id), "--out-json", str(out_json), "--agent", str(args.agent),
           "--group", str(args.group), "--stage", str(args.stage), "--prereg-id", str(args.prereg_id),
           "--mode", str(args.mode)]
    if raw_id:
        cmd += ["--live-run-id", str(raw_id)]
    return cmd


LIVE_RUN_ID_RE = re.compile(r"^[a-z0-9]{8}$")


def check_live_run_id(args: argparse.Namespace) -> None:
    """``--live-run-id`` = the live F-raw (E02) run that holds the DEC-009 telemetry of the SAM worker.

    A SAM-only recovery exists only because a live F-raw run was finalized, so it must name it; on the raw/both paths
    the id would be meaningless (that run *is* the raw variant) and is refused."""
    lid = getattr(args, "live_run_id", None)
    variant = getattr(args, "upload_variant", "both")
    if variant == "sam" and args.mode != "disabled" and not lid:
        raise SystemExit("--upload-variant sam needs --live-run-id <F-raw run id> (audit #65 corr. 2: the E03 run "
                         "must keep live_session_run_id)")
    if lid is not None:
        if variant != "sam":
            raise SystemExit("--live-run-id is only valid with --upload-only --upload-variant sam")
        if args.mode == "offline":  # audit #67 P3: offline cannot query Forge, so the E02 link is unverifiable
            raise SystemExit("--live-run-id needs --mode online (verified on Forge); offline mode is refused")
        if not LIVE_RUN_ID_RE.match(lid):
            raise SystemExit(f"--live-run-id {lid!r} is not a Forge run id ([a-z0-9]{{8}})")


def _fetch_forge_run(run_id: str) -> Any:
    import wandb

    from roadobs.tracking import DEFAULT_ENTITY, DEFAULT_PROJECT

    ent = os.environ.get("ROADOBS_WANDB_ENTITY", DEFAULT_ENTITY)
    proj = os.environ.get("ROADOBS_WANDB_PROJECT", DEFAULT_PROJECT)
    return wandb.Api(timeout=60).run(f"{ent}/{proj}/{run_id}")


def verify_live_run_forge(args: argparse.Namespace, fetch: Any = _fetch_forge_run) -> dict[str, Any]:
    """Audit #66 (P2/corr. 4): ``--live-run-id`` must name an existing Forge run that is the live F-raw (E02) run of
    *this* task (``task_id == <task>-raw``), not only a well-formed id. Online mode only (offline cannot query)."""
    lid = args.live_run_id
    try:
        run = fetch(lid)
    except Exception as exc:  # noqa: BLE001 - any API failure = unverifiable link, refuse
        raise SystemExit(f"--live-run-id {lid}: Forge run not found / not readable ({type(exc).__name__}: {exc})")
    cfg = dict(getattr(run, "config", {}) or {})
    want_task = f"{args.task_id}-raw"
    got = {"experiment_id": cfg.get("experiment_id"), "task_id": cfg.get("task_id"),
           "state": getattr(run, "state", None)}
    if got["experiment_id"] != "E02" or got["task_id"] != want_task:
        raise SystemExit(f"--live-run-id {lid} is not the live F-raw run of this task: experiment_id="
                         f"{got['experiment_id']!r} (need 'E02'), task_id={got['task_id']!r} (need {want_task!r})")
    return got


def upload_only(data: dict[str, Any], args: argparse.Namespace, out_json: Path, prov_fn: Any = None) -> list[Any]:
    verify_upload_json(data, args)  # audit #62 corr. 3: before any wait / Forge session
    check_live_run_id(args)
    if getattr(args, "live_run_id", None) and args.mode == "online":
        print(f"[eval_flowclas] live run verified on Forge: {verify_live_run_forge(args)}", flush=True)
    if args.mode != "disabled" and args.stage == "exp":
        _wait_clean_tree(args.clean_wait_min)
    return [_log_variant_to_forge(data, key, args, out_json, prov_fn=prov_fn,
                                  live_run_id=getattr(args, "live_run_id", None) if key == "sam" else None)
            for key in upload_variants(data, args.upload_variant)]


def _git_dirty_paths() -> list[str]:
    res = subprocess.run(["git", "-C", str(WS), "status", "--porcelain"], capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        return ["<git status failed>"]
    return [ln for ln in res.stdout.splitlines() if ln.strip()]


CLEAN_POLL_S = 30.0


def _wait_clean_tree(max_wait_min: float, poll_s: float | None = None) -> None:
    """Block until ``git status --porcelain`` is empty (ForgeRun stage=exp refuses dirty trees).

    Root cause of the 2026-12-23 RA-60 failure: the tree was dirtied *after* the queue's clean-tree check, so the
    end-of-job Forge upload raised ContractError after 25 min of GPU work. The worker's own git state is recorded
    separately (``worker_git_sha`` / ``worker_git_dirty``), so waiting changes nothing about what was computed.
    On timeout we fall through and let ForgeRun raise; ``--upload-only`` re-uploads the saved JSON later.
    """
    poll_s = CLEAN_POLL_S if poll_s is None else poll_s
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
        "manifest_sha256": _sha256(WS / "manifests/road_anomaly_60.json"),
    }
    ok: dict[str, bool] = {}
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
        try:  # audit #62 corr. 3: a JSON computed on another manifest file is refused before any Forge session
            _log_variant_to_forge(dict(fake_data, manifest_sha256="0" * 64), "raw", ns, out_p)
            ok["upload_sha_refused"] = False
        except SystemExit:
            ok["upload_sha_refused"] = True
        try:
            verify_upload_json({k: v for k, v in fake_data.items() if k != "manifest_sha256"}, ns)
            ok["upload_missing_sha_refused"] = False
        except SystemExit:
            ok["upload_missing_sha_refused"] = True
        # DEC-009 driver: stub worker prints progress lines + writes the JSON while the raw ForgeRun is open live
        import roadobs.tracking as tr

        stub_prov = lambda ckpt_paths, manifest_path: _stub_prov(manifest_path)  # noqa: E731
        live = dict(new, gflops_per_frame_raw=123.0, gflops_per_frame_sam=float("nan"))
        src_json = Path(td) / "src.json"
        src_json.write_text(json.dumps(live), encoding="utf-8")
        wj = Path(td) / "w.json"
        stub = Path(td) / "stub.py"
        stub.write_text("import sys\nassert sys.stdin.readline().strip() == 'go', 'started before ForgeRun init'\n"
                        "for i in range(1, 4): print(f'[flowclas RA-classic] {i}/3 img{i} lat=1.25s sam_masks=7')\n"
                        f"open({str(wj)!r}, 'w').write(open({str(src_json)!r}).read())\n", encoding="utf-8")
        logged: list[dict[str, Any]] = []
        fins: list[dict[str, Any]] = []
        orig_log, orig_fin = tr.ForgeRun.log, tr.ForgeRun.finalize
        tr.ForgeRun.log = lambda self, m, step=None: logged.append(dict(m))  # type: ignore[method-assign]

        def spy_fin(self: Any, **kw: Any) -> None:
            fins.append({"stats_pid": self.stats_pid, "interval": self.stats_sampling_interval,
                         "gflops": kw["metrics"].get("gflops_per_frame"),
                         "session": kw["metrics"].get("forge_session_s"),
                         "init": kw["metrics"].get("forge_init_s")})
            return orig_fin(self, **kw)

        tr.ForgeRun.finalize = spy_fin  # type: ignore[method-assign]
        try:
            ns2 = argparse.Namespace(**vars(ns), use_sam=True)
            rc = drive_live(ns2, wj, [sys.executable, str(stub)], prov_fn=stub_prov)
        finally:
            tr.ForgeRun.log, tr.ForgeRun.finalize = orig_log, orig_fin  # type: ignore[method-assign]
        ok["driver_live_progress"] = rc == 0 and [r["live/frames_done"] for r in logged] == [1, 2, 3]
        ok["driver_live_stats_pid"] = (len(fins) == 2 and fins[0]["stats_pid"] is not None
                                       and fins[0]["interval"] == 5.0)
        ok["gflops_logged"] = (fins[0]["gflops"] == 123.0 and math.isnan(fins[1]["gflops"])
                               and fins[0]["session"] > 0 and math.isnan(fins[1]["session"]))
        ok["worker_released_after_forge_init"] = fins[0]["init"] >= 0 and math.isnan(fins[1]["init"])

        # audit #64 corr. 2: the tree gets dirtied after the live F-raw run is finalized (council commit cycle);
        # the post-worker SAM ForgeRun(stage=exp) must wait for a clean tree instead of raising ContractError.
        import dataclasses

        g = globals()
        st = {"left": 0, "arm": 0, "polls": 0}

        def fake_dirty() -> list[str]:
            st["polls"] += 1
            if st["left"] > 0:
                st["left"] -= 1
                return [" M coord/BOARD.md"]
            return []

        def dirty_prov(ckpt_paths: Any, manifest_path: Path) -> Any:
            return dataclasses.replace(_stub_prov(manifest_path), git_dirty=st["left"] > 0, ckpt_sha256="0" * 64)

        def arm_fin(self: Any, **kw: Any) -> None:
            fins2.append(self.task_id)
            st["left"] = st["arm"]  # dirty the tree right after the F-raw finalize
            st["arm"] = 0
            return orig_fin(self, **kw)

        orig_dirty, orig_poll = g["_git_dirty_paths"], g["CLEAN_POLL_S"]
        g["_git_dirty_paths"], g["CLEAN_POLL_S"] = fake_dirty, 0.0
        tr.ForgeRun.log, tr.ForgeRun.finalize = (lambda self, m, step=None: None), arm_fin  # type: ignore[method-assign]
        ns3 = argparse.Namespace(**{**vars(ns), "stage": "exp", "use_sam": True, "clean_wait_min": 1.0,
                                    "track": "anomaly"})
        try:
            fins2: list[str] = []
            st.update(left=0, arm=2, polls=0)
            rc3 = drive_live(ns3, wj, [sys.executable, str(stub)], prov_fn=dirty_prov)
            ok["dirty_tree_sam_waits_then_uploads"] = (rc3 == 0 and fins2 == ["V2-selftest-raw", "V2-selftest-sam"]
                                                       and st["polls"] == 3)
            fins2 = []
            st.update(left=0, arm=10**6, polls=0)  # tree never gets clean: SAM refused, F-raw already finalized
            try:
                drive_live(argparse.Namespace(**{**vars(ns3), "clean_wait_min": 0.0}), wj,
                           [sys.executable, str(stub)], prov_fn=dirty_prov)
                ok["dirty_tree_forever_refused"] = False
            except tr.ContractError:
                ok["dirty_tree_forever_refused"] = fins2 == ["V2-selftest-raw"]
        finally:
            g["_git_dirty_paths"], g["CLEAN_POLL_S"] = orig_dirty, orig_poll
            tr.ForgeRun.log, tr.ForgeRun.finalize = orig_log, orig_fin  # type: ignore[method-assign]
        ok["upload_variant_sam_only"] = (upload_variants(fake_data, "sam") == ["sam"]
                                         and upload_variants(fake_data, "both") == ["raw", "sam"]
                                         and upload_variants(fake_data, "raw") == ["raw"]
                                         and upload_variants(dict(fake_data, sam=None), "both") == ["raw"])
        try:
            upload_variants(dict(fake_data, sam=None), "sam")
            ok["upload_variant_sam_missing_refused"] = False
        except SystemExit:
            ok["upload_variant_sam_missing_refused"] = True

        # audit #65 corr. 2: the printed SAM recovery parses back to the same Forge-shaping flags + live link, and the
        # upload-only SAM path records live_session_run_id on the E03 run (one run, no duplicate E02).
        rec = sam_recovery_cmd(ns3, wj, "abc12345")
        ra = build_parser().parse_args(rec[4:])
        ok["recovery_cmd_complete"] = (rec[0] == "PYTHONPATH=src:eval:scripts" and ra.upload_only
                                       and ra.upload_variant == "sam" and ra.live_run_id == "abc12345"
                                       and all(getattr(ra, k) == getattr(ns3, k) for k in
                                               ("prereg_id", "mode", "stage", "group", "agent", "task_id", "track"))
                                       and ra.out_json == wj and ra.manifest == ns3.manifest)
        inits: list[dict[str, Any]] = []
        orig_init = tr.ForgeRun.__init__

        def spy_init(self: Any, *a: Any, **kw: Any) -> None:
            inits.append({"task_id": kw.get("task_id"), "cfg": dict(kw.get("config") or {})})
            orig_init(self, *a, **kw)

        tr.ForgeRun.__init__ = spy_init  # type: ignore[method-assign]
        try:
            ns4 = argparse.Namespace(**{**vars(ns), "upload_variant": "sam", "live_run_id": "abc12345",
                                        "clean_wait_min": 0.0})
            upload_only(fake_data, ns4, out_p, prov_fn=stub_prov)
        finally:
            tr.ForgeRun.__init__ = orig_init  # type: ignore[method-assign]
        ok["upload_only_sam_keeps_live_link"] = (
            [i["task_id"] for i in inits] == ["V2-selftest-sam"]
            and inits[0]["cfg"].get("live_session_run_id") == "abc12345"
            and inits[0]["cfg"].get("experiment_id") == "E03"
            and str(inits[0]["cfg"].get("forge_session", "")).startswith("post-worker upload; live telemetry in run"))
        refused = []
        for bad in ({"upload_variant": "sam", "live_run_id": None, "mode": "online"},  # live link lost
                    {"upload_variant": "both", "live_run_id": "abc12345"},  # raw variant is the live run itself
                    {"upload_variant": "sam", "live_run_id": "ABC-1234"},  # not a Forge run id
                    {"upload_variant": "sam", "live_run_id": "abc12345", "mode": "offline"}):  # unverifiable
            try:
                check_live_run_id(argparse.Namespace(**{**vars(ns), **bad}))
                refused.append(False)
            except SystemExit:
                refused.append(True)
        ok["live_run_id_misuse_refused"] = all(refused) and len(refused) == 4
        # audit #66 corr. 4: the id must resolve to this task's E02 F-raw run on Forge (fetch stubbed, no network)
        class _R:
            def __init__(self, cfg: dict[str, Any]) -> None:
                self.config, self.state = cfg, "finished"

        def _missing(_rid: str) -> Any:
            raise ValueError("Could not find run")

        nsl = argparse.Namespace(**{**vars(ns), "upload_variant": "sam", "live_run_id": "abc12345"})
        good_run = _R({"experiment_id": "E02", "task_id": f"{nsl.task_id}-raw"})
        verdicts = []
        for name, fetch in (("other_task", lambda _r: _R({"experiment_id": "E02", "task_id": "V2-other-raw"})),
                            ("e03_run", lambda _r: _R({"experiment_id": "E03", "task_id": f"{nsl.task_id}-raw"})),
                            ("missing_run", _missing)):
            try:
                verify_live_run_forge(nsl, fetch=fetch)
                verdicts.append((name, False))
            except SystemExit:
                verdicts.append((name, True))
        ok["live_run_id_forge_checked"] = (all(v for _, v in verdicts)
                                           and verify_live_run_forge(nsl, fetch=lambda _r: good_run)["task_id"]
                                           == f"{nsl.task_id}-raw")
    good = all(ok.values())
    print(json.dumps({"eval_flowclas_self_test": "PASS" if good else "FAIL", "variants_tested": ["raw", "sam"],
                      **ok}, indent=2))
    return 0 if good else 1


def _stub_prov(manifest_path: Path) -> Any:
    """Self-test provenance with the real eval/manifests hash state but no 3 GiB checkpoint hashing."""
    from roadobs.tracking import collect_provenance

    return collect_provenance(ckpt_paths={}, manifest_path=manifest_path)


def build_parser() -> argparse.ArgumentParser:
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
    ap.add_argument("--agent", default=None, help="default: the agent token of the queue job id (ROADOBS_JOB_ID), "
                    "else gemini (iter #64: d35tvnws / nzl4isfl were a claude job labelled gemini)")
    ap.add_argument("--stage", default="exp", choices=("smoke", "debug", "exp"))
    ap.add_argument("--prereg-id", default="PREREG_V2")
    ap.add_argument("--group", default="V2-01-baselines")
    ap.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    ap.add_argument("--worker-out", type=Path, default=None)
    ap.add_argument("--wait-go", action="store_true", help="(internal) worker: block on stdin 'go' from the driver")
    ap.add_argument("--upload-only", action="store_true")
    ap.add_argument("--upload-variant", choices=("both", "raw", "sam"), default="both",
                    help="--upload-only: which variant(s) to re-upload (sam = recover only a failed post-worker "
                         "SAM upload; the live F-raw run already exists)")
    ap.add_argument("--clean-wait-min", type=float, default=90.0,
                    help="stage=exp Forge upload waits up to N min for a clean git tree (the council dirties "
                         "coord/ mid-cycle and commits at cycle end); results JSON is already on disk")
    ap.add_argument("--live-run-id", default=None,
                    help="--upload-only --upload-variant sam: the live F-raw (E02) run id that holds the DEC-009 "
                         "telemetry; recorded as live_session_run_id on the E03 run (audit #65 corr. 2)")
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    if args.agent is None:
        m_job = re.match(r"P\d-\d{8}T\d{6}Z-([a-z0-9]+)-", os.environ.get("ROADOBS_JOB_ID", ""))
        args.agent = m_job.group(1) if m_job else "gemini"

    if args.self_test:
        return _self_test()
    for req in ("manifest", "track", "task_id", "out_json"):
        if getattr(args, req) is None:
            ap.error(f"--{req.replace('_', '-')} is required")

    if args.worker_out is not None:
        if args.wait_go:  # audit #63 corr. 3: no GPU work before the driver's ForgeRun is initialised
            go = sys.stdin.readline().strip()
            if go != "go":
                raise SystemExit(f"worker: driver did not send 'go' (got {go!r}); no GPU work done")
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
        if args.mode == "disabled":
            rc = subprocess.run(cmd, cwd=str(WS)).returncode
            return rc if (rc != 0 or out_json.exists()) else 1
        if args.stage == "exp":
            _wait_clean_tree(args.clean_wait_min)  # queue started us on a clean tree: normally returns at once
        return drive_live(args, out_json, [*cmd, "--wait-go"])  # DEC-009: live for the whole GPU execution

    data = json.loads(out_json.read_text(encoding="utf-8"))
    if args.mode != "disabled":
        upload_only(data, args, out_json)
    else:
        verify_upload_json(data, args)
        check_live_run_id(args)
    return 0


def upload_variants(data: dict[str, Any], which: str) -> list[str]:
    """audit #64 corr. 2: ``--upload-variant sam`` re-uploads only E03, so recovering a failed SAM upload after the
    live F-raw run was finalized does not create a duplicate E02 run."""
    if which == "sam" and data.get("sam") is None:
        raise SystemExit("--upload-variant sam but the JSON holds no SAM block; refusing")
    keys = ["raw"] if which in ("both", "raw") else []
    if which in ("both", "sam") and data.get("sam") is not None:
        keys.append("sam")
    return keys


if __name__ == "__main__":
    raise SystemExit(main())
