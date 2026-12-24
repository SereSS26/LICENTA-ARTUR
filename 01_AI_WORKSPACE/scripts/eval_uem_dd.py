#!/usr/bin/env python3
"""Evaluate frozen UEM D-D on a verified manifest and log results live to CoreWeave Forge.

Two-process design for strict offline safety + online Forge telemetry:
1. Worker mode (`--worker-out <json>`): loads UEMDDRunner (which installs the PEP 578
   in-process offline network guard), verifies every image & label SHA-256 against the
   manifest, runs official UEM D-D sliding-window FP32 inference, computes both official
   SMIYC (768-bin + component) metrics and exact torchmetrics-equivalent AP/FPR95 via
   `eval/smiyc_wrapper.py`, measures synchronized per-frame latency & peak VRAM, and writes
   only compact summary + per-image/per-component JSON (zero FP32 score maps on disk).
2. Driver mode (default): spawns `--worker-out` as a child process, then uploads the
   verified provenance, metrics, and `wandb.Table` rows live to CoreWeave Forge
   (`arturseres26-upt/roadobs-uem`) via `roadobs.tracking.ForgeRun`.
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

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_label(path: Path, remap: dict[str, int]) -> Any:
    import cv2
    import numpy as np

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read label {path}")
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    arr = raw.astype(np.uint8, copy=False)
    if remap:
        lut = np.arange(256, dtype=np.uint8)
        for k, v in remap.items():
            lut[int(k)] = int(v)
        return lut[arr]
    return arr.copy()


CACHE_CHANNELS = ("llr", "ood", "idd_max_logit", "idd_under_ood")  # fp16 in cache; + sem_argmax uint8


def _uem_cache_writer(runner: Any, manifest_path: Path, split: str, precision: str, tag: str | None,
                      fast: dict[str, Any] | None = None, max_frames: int | None = None) -> Any:
    """DEC-008 FP16 cache writer for UEM D-D z=1 (cache_io refuses HOLDOUT / SOS and enforces the 40 GiB cap)."""
    from roadobs.cache_io import ScoreCacheWriter, compute_cache_key, sha256_file as c_sha
    from roadobs.tracking import git_state

    git_sha, git_dirty = git_state(WS)  # the queue guarantees a clean tree at job start; the writer re-checks
    code_sha = {"uem_dd.py": c_sha(WS / "src/roadobs/inference/uem_dd.py"), "eval_uem_dd.py": c_sha(Path(__file__))}
    ckpt = {k: v["sha256"] for k, v in runner.provenance["assets"].items()}
    preproc = {"window": list(runner.window), "stride": list(runner.stride), "precision": precision, "z": 1}
    if fast is not None:  # only non-default fast modes enter the key (legacy keys stay bit-exact)
        preproc["fast"] = dict(fast)
        code_sha["uem_fast.py"] = c_sha(WS / "src/roadobs/inference/uem_fast.py")
    if max_frames is not None:  # audit #59: a first-N subset must never share a key with the full split
        preproc["max_frames"] = int(max_frames)
    key = compute_cache_key(model_name="UEM-D-D", ckpt_sha256=ckpt, manifest_sha256=c_sha(manifest_path),
                            preproc_spec=preproc, runner_code_sha256=json.dumps(code_sha, sort_keys=True),
                            extra={"channels": list(CACHE_CHANNELS) + ["sem_argmax"]}, git_sha=git_sha)
    default_tag = f"uem_dd_z1_{precision}" + (f"_wb{fast['window_batch']}_{fast['attn']}" if fast else "")
    return ScoreCacheWriter(split=split, tag=tag or default_tag, cache_key=key,
                            manifest_path=str(manifest_path.relative_to(WS)), git_sha=git_sha, git_dirty=git_dirty,
                            meta={"model": "UEM-D-D", "preproc": preproc, "code_sha256": code_sha, "ckpt_sha256": ckpt,
                                  "queue_git_sha": os.environ.get("ROADOBS_GIT_SHA"),
                                  "channels": list(CACHE_CHANNELS) + ["sem_argmax"]})


def governance_config(split: str, track: str, max_frames: int | None, precision: str, msda: str,
                      window_batch: int, attn: str) -> dict[str, Any]:
    """Canonical config hashed by governance.require_registered (audit #59: CONFIRM splits gated in this evaluator)."""
    return {"experiment_id": "UEM-DD-eval", "model": "UEM-D-D", "split": split, "track": track,
            "subset": f"first_{max_frames}_of_manifest" if max_frames is not None else "full",
            "precision": precision, "msda": msda, "window_batch": int(window_batch), "attn": attn}


def _cache_arrays(scores: Any, llr_np: Any) -> dict[str, Any]:
    out = {"llr": llr_np}
    for k in CACHE_CHANNELS[1:]:
        out[k] = getattr(scores, k).detach().float().cpu().numpy()
    out["sem_argmax"] = scores.sem_argmax.detach().cpu().numpy().astype("uint8")
    return out


def run_offline_worker(
    manifest_path: Path, track: str, worker_out: Path, max_frames: int | None, exact_pixel_metrics: bool = True,
    precision: str = "fp32", save_cache: bool = False, cache_tag: str | None = None, msda: str = "auto",
    window_batch: int = 0, attn: str = "naive",
) -> int:
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    sys.dont_write_bytecode = True

    import numpy as np
    import torch
    import smiyc_wrapper as sw
    from roadobs.inference.uem_dd import UEMDDRunner, read_image_rgb

    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    remap = raw_manifest.get("label_remap", {})
    items = raw_manifest["items"]
    if max_frames is not None:
        items = items[:max_frames]

    manifest_entries = sw.load_manifest(manifest_path)
    if max_frames is not None:
        manifest_entries = manifest_entries[:max_frames]

    from roadobs.governance import require_registered  # FINAL refused; CONFIRM needs a prospective entry at HEAD
    gov = require_registered(raw_manifest["split"], governance_config(raw_manifest["split"], track, max_frames,
                                                                      precision, msda, window_batch, attn),
                             manifest_path=manifest_path)  # audit #61 corr. 2: manifest SHA + FINAL items first
    print(f"[eval_uem_dd] governance: {json.dumps(gov, sort_keys=True)}", flush=True)

    # Load model with full provenance & PEP 578 offline guard
    runner = UEMDDRunner.load("cuda", apply_budget=True)
    if precision not in ("fp32", "bf16", "tf32"):
        raise ValueError(f"precision {precision!r}")
    if precision == "tf32":  # iter #59 profiler: wb9+tf32 = 2.1x, |dllr| <= 0.08 (bf16: 1.7x, |dllr| <= 2.05)
        torch.backends.cuda.matmul.allow_tf32 = True  # set AFTER the load guard (which pins torch defaults)
    # audit #57 obs. 2: never let MSDeformAttn swap kernels silently. auto = count (fp32) / fp32-kernel guard (bf16)
    from roadobs.inference import msda_guard
    msda_mode = ("fp32" if precision == "bf16" else "count") if msda == "auto" else msda
    msda_stats = msda_guard.install(msda_mode, model=runner.model)
    # DEC-008 fast mode (iter #59): batched upstream windows and/or SDPA attention; 0 / naive = upstream path
    from roadobs.inference import uem_fast
    n_sdpa = uem_fast.install_sdpa(runner.model) if attn == "sdpa" else 0
    if attn == "sdpa" and n_sdpa != 12:
        raise RuntimeError(f"SDPA swap bound {n_sdpa} DINOv2 attention modules, expected 12 (ViT-B/14)")
    score_fn = (lambda im: uem_fast.score_batched(runner, im, window_batch)) if window_batch > 0 else runner.score
    fast = {"window_batch": window_batch, "attn": attn} if (window_batch > 0 or attn != "naive") else None
    writer = (_uem_cache_writer(runner, manifest_path, raw_manifest["split"], precision, cache_tag, fast,
                                max_frames)
              if save_cache else None)
    import contextlib
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if precision == "bf16" else contextlib.nullcontext
    spill = "/tmp" if len(manifest_entries) > 100 else None
    ev = sw.SMIYCEvaluator(manifest_entries, sw.EvalConfig(track=track, exact_pixel_metrics=exact_pixel_metrics, spill_dir=spill))

    latencies_ms: list[float] = []
    win_counts: list[int] = []
    score_min, score_max = float("inf"), float("-inf")
    per_image_extra: dict[str, dict[str, Any]] = {}

    torch.cuda.reset_peak_memory_stats()
    for idx, (entry, raw_item) in enumerate(zip(manifest_entries, items)):
        img_path = WS / raw_item["image"]
        lbl_path = WS / raw_item["label"]
        if sha256_file(img_path) != raw_item["sha256"]:
            raise RuntimeError(f"Image SHA-256 mismatch for {entry.image_id}")
        if "label_sha256" in raw_item and sha256_file(lbl_path) != raw_item["label_sha256"]:
            raise RuntimeError(f"Label SHA-256 mismatch for {entry.image_id}")

        img_rgb = read_image_rgb(img_path)
        lbl_hw = load_label(lbl_path, remap)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with amp():
            scores = score_fn(img_rgb)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        llr_np = scores.llr.detach().float().cpu().numpy()
        score_min = min(score_min, float(np.min(llr_np)))
        score_max = max(score_max, float(np.max(llr_np)))
        latencies_ms.append(dt_ms)
        win_counts.append(int(scores.n_windows))
        per_image_extra[entry.image_id] = {"n_windows": int(scores.n_windows), "lat_ms": round(dt_ms, 2)}

        ev.add(entry.image_id, llr_np, lbl_hw)
        if idx == 0:
            msda_stats.check_bound()  # fail fast (iter #58 lost 4 jobs x 60 frames to an end-of-run check)
        if writer is not None:
            writer.write_frame(entry.image_id, _cache_arrays(scores, llr_np),
                               extra={"lat_ms": round(dt_ms, 2), "n_windows": int(scores.n_windows)})
        del scores, llr_np
        if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
            print(f"[eval_uem_dd] {idx + 1}/{len(items)} done (last={dt_ms:.1f} ms, wins={win_counts[-1]})", flush=True)

    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_reserved_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)

    cache_meta = str(writer.finalize().relative_to(WS)) if writer is not None else None
    res = ev.finalize()
    payload = res.forge_payload()
    metrics = dict(payload["metrics"])

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    metrics.update({
        "lat_p50_ms": float(np.percentile(lat_arr, 50)),
        "lat_p95_ms": float(np.percentile(lat_arr, 95)),
        "lat_mean_ms": float(np.mean(lat_arr)),
        "win_per_frame_mean": float(np.mean(win_counts)),
        "vram_peak_alloc_gib": float(peak_alloc_gib),
        "vram_peak_reserved_gib": float(peak_reserved_gib),
        "score_min": float(score_min),
        "score_max": float(score_max),
        **msda_stats.as_metrics(),
    })
    msda_stats.check_bound()  # iter #59: D-D contains 0 MSDeformAttn -> 0 calls is the correct outcome

    per_image = []
    for row in payload["per_image"]:
        r = dict(row)
        r.update(per_image_extra.get(r["image_id"], {}))
        per_image.append(r)

    out_obj = {
        "split": raw_manifest["split"],
        "track": track,
        "manifest": str(manifest_path.relative_to(WS)),
        "n_evaluated": payload["n_evaluated"],
        "n_manifest": payload["n_manifest"],
        "n_manifest_full": len(raw_manifest["items"]),  # audit #61 corr. 3: subset scope travels with the JSON
        "manifest_sha256": sha256_file(manifest_path),  # audit #62 corr. 2: verified again at (--upload-only) upload
        "metrics": metrics,
        "per_image": per_image,
        "per_component": payload["per_component"],
        "allow_nan_keys": sorted(payload.get("allow_nan_keys", ())),
        "provenance_runner": runner.provenance,
        "precision": precision,
        "msda": msda_stats.as_dict(),
        "window_batch": window_batch,
        "attn": attn,
        "n_sdpa_modules": n_sdpa,
        "max_frames": max_frames,
        "governance": gov,
        "cache_meta": cache_meta,
        "git_sha": os.environ.get("ROADOBS_GIT_SHA"),
        "git_dirty": os.environ.get("ROADOBS_GIT_DIRTY"),
        "queue_job": os.environ.get("ROADOBS_JOB_ID"),
    }
    worker_out.parent.mkdir(parents=True, exist_ok=True)
    worker_out.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, indent=2), flush=True)
    return 0


def _wait_clean_tree(max_wait_min: float, poll_s: float = 30.0) -> None:
    """Wait for ``git status --porcelain`` to be empty before a clean-tree Forge stage (council dirties coord/
    mid-cycle and commits at cycle end); on timeout fall through and let ForgeRun refuse (then ``--upload-only``)."""
    def dirty() -> list[str]:
        r = subprocess.run(["git", "-C", str(WS), "status", "--porcelain"], capture_output=True, text=True, timeout=60)
        return [ln for ln in r.stdout.splitlines() if ln.strip()] if r.returncode == 0 else ["<git status failed>"]
    t0 = time.time()
    d = dirty()
    while d and time.time() - t0 < max_wait_min * 60.0:
        print(f"[eval_uem_dd] tree dirty ({len(d)} paths, e.g. {d[:3]}); waiting before Forge upload", flush=True)
        time.sleep(poll_s)
        d = dirty()


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate UEM D-D and log live to CoreWeave Forge")
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--track", choices=("obstacle", "anomaly"), required=True)
    ap.add_argument("--stage", default="g1", choices=("smoke", "debug", "g0", "g1", "g2", "exp", "final"))
    ap.add_argument("--task-id", required=True)
    ap.add_argument("--prereg-id", default="G1")
    ap.add_argument("--agent", default="gemini")
    ap.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-exact-pixel-metrics", action="store_true", help="Skip exact RAM-heavy pixel metrics for >100 large frames")
    ap.add_argument("--worker-out", type=Path, default=None, help="Internal offline worker mode")
    ap.add_argument("--upload-only", type=Path, default=None, help="Upload an already-computed offline worker JSON to Forge")
    ap.add_argument("--precision", default="fp32", choices=("fp32", "bf16", "tf32"),
                    help="bf16 = torch.autocast around the unchanged runner (DEC-008 fast mode; parity-tested)")
    ap.add_argument("--save-cache", action="store_true", help="DEC-008 FP16 cache of llr/ood/idd_max_logit/idd_under_ood + sem_argmax")
    ap.add_argument("--cache-tag", default=None)
    ap.add_argument("--msda", default="auto", choices=("auto", "count", "fp32"),
                    help="MSDeformAttn guard: auto = count (fp32 run) / fp32 CUDA kernel under bf16 autocast")
    ap.add_argument("--window-batch", type=int, default=0,
                    help="DEC-008 fast mode: feed k upstream windows per forward (0 = upstream sliding_window_inference)")
    ap.add_argument("--attn", default="naive", choices=("naive", "sdpa"),
                    help="sdpa = process-local F.scaled_dot_product_attention swap in DINOv2 (parity-gated)")
    ap.add_argument("--group", default=None, help="Forge group tag, e.g. V2-01-baselines")
    ap.add_argument("--clean-wait-min", type=float, default=90.0)
    args = ap.parse_args()

    manifest_path = args.manifest if args.manifest.is_absolute() else (WS / args.manifest)
    if args.worker_out is not None:
        return run_offline_worker(
            manifest_path, args.track, args.worker_out, args.max_frames,
            exact_pixel_metrics=not args.no_exact_pixel_metrics,
            precision=args.precision, save_cache=args.save_cache, cache_tag=args.cache_tag, msda=args.msda,
            window_batch=args.window_batch, attn=args.attn,
        )

    import re
    from roadobs.governance import tier_tags
    from roadobs.inference.uem_dd import CKPT_DIR, DINO_PTH
    from roadobs.tracking import ForgeRun, collect_provenance, verify_worker_manifest_sha

    def _collect_prov() -> Any:
        return collect_provenance(
            ckpt_paths={
                "d_d": CKPT_DIR / "d_d.ckpt",
                "linear_segmentor": CKPT_DIR / "linear-segmentor.ckpt",
                "dinov2_vitb14_reg4": DINO_PTH,
            },
            manifest_path=manifest_path,
        )

    def _derive_allow_nan(data_obj: dict[str, Any]) -> set[str]:
        allow = set(data_obj.get("allow_nan_keys", ()))
        for k, v in data_obj["metrics"].items():
            if k.startswith("n_comp_bin_") and v == 0:
                allow.add("recall_bin_" + k[len("n_comp_bin_"):])
        return allow

    if args.upload_only is not None:
        out_json = args.upload_only if args.upload_only.is_absolute() else (WS / args.upload_only)
        data = json.loads(out_json.read_text(encoding="utf-8"))
        # audit #61 corr. 3: the subset scope comes from the worker JSON, never from (forgettable) CLI flags
        if args.max_frames is not None and args.max_frames != data.get("max_frames"):
            raise SystemExit(f"--max-frames {args.max_frames} != worker max_frames {data.get('max_frames')}")
        args.max_frames = data.get("max_frames")
        if (WS / data["manifest"]).resolve() != manifest_path.resolve():
            raise SystemExit(f"--manifest {manifest_path} != worker manifest {data['manifest']}")
        if args.mode != "disabled" and args.stage not in ("smoke", "debug"):
            _wait_clean_tree(args.clean_wait_min)
        prov = _collect_prov()
        # audit #62 corr. 2: the worker's manifest SHA-256 (or, for pre-#62 JSONs, the one its governance record
        # verified) must equal the current manifest file and the provenance; otherwise refuse the upload.
        verify_worker_manifest_sha(data.get("manifest_sha256") or (data.get("governance") or {}).get("manifest_sha256"),
                                   manifest_path, prov)
        cfg = {
            "model": "UEM-D-D",
            "precision": data.get("precision", "fp32"),
            "cache_meta": data.get("cache_meta"),
            "worker_git_sha": data.get("git_sha"),
            "worker_git_dirty": data.get("git_dirty"),
            "queue_job": data.get("queue_job"),
            "track": args.track,
            "window": [518, 1036],
            "stride": [140, 140],
            "max_frames": args.max_frames,
            "subset": f"first_{args.max_frames}_of_manifest" if args.max_frames is not None else "full",
            "msda": data.get("msda"),
            "window_batch": data.get("window_batch", 0),
            "attn": data.get("attn", "naive"),
        }
        with ForgeRun(
            stage=args.stage,
            task_id=args.task_id,
            agent=args.agent,
            split=data["split"],
            prereg_id=args.prereg_id,
            provenance=prov,
            config=cfg,
            mode=args.mode,
            tags=tuple(t for t in (f"group:{args.group}" if args.group else None,
                                   f"precision:{data.get('precision', 'fp32')}", "model:uem_dd",
                                   f"window_batch:{data.get('window_batch', 0)}", f"attn:{data.get('attn', 'naive')}",
                                   "parity-only" if args.max_frames is not None else None,
                                   "subset" if data["n_manifest"] != data.get("n_manifest_full", data["n_manifest"])
                                   else None,
                                   *tier_tags(data["split"])) if t),
        ) as run:
            run.finalize(
                n_evaluated=data["n_evaluated"],
                n_manifest=data["n_manifest"],
                metrics=data["metrics"],
                per_image=data["per_image"],
                per_component=data["per_component"],
                allow_nan_keys=_derive_allow_nan(data),
            )
            print(f"[eval_uem_dd] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
        return 0

    # Driver mode (DEC-009): open ForgeRun live while air-gapped GPU worker runs so W&B captures
    # real-time System GPU telemetry (Process GPU Memory/Util via stats_pid=proc.pid) + live progress curves.
    if args.mode != "disabled" and args.stage not in ("smoke", "debug"):
        _wait_clean_tree(args.clean_wait_min)
    manifest_meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_name = str(manifest_meta["split"])
    prov = _collect_prov()

    out_json = WS / "results" / args.stage / f"{args.task_id}.json"
    cmd = [
        sys.executable, "-B", str(Path(__file__).resolve()),
        "--manifest", str(manifest_path),
        "--track", args.track,
        "--task-id", args.task_id,
        "--worker-out", str(out_json),
    ]
    if args.max_frames is not None:
        cmd.extend(["--max-frames", str(args.max_frames)])
    if args.no_exact_pixel_metrics:
        cmd.append("--no-exact-pixel-metrics")
    cmd += ["--precision", args.precision, "--msda", args.msda,
            "--window-batch", str(args.window_batch), "--attn", args.attn]
    if args.save_cache:
        cmd.append("--save-cache")
    if args.cache_tag:
        cmd += ["--cache-tag", args.cache_tag]

    print(f"[eval_uem_dd] Running air-gapped GPU worker -> {out_json}", flush=True)
    proc = subprocess.Popen(
        cmd, cwd=str(WS), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    cfg = {
        "model": "UEM-D-D",
        "precision": args.precision,
        "save_cache": bool(args.save_cache),
        "cache_tag": args.cache_tag,
        "track": args.track,
        "window": [518, 1036],
        "stride": [140, 140],
        "max_frames": args.max_frames,
        "subset": f"first_{args.max_frames}_of_manifest" if args.max_frames is not None else "full",
        "msda": args.msda,
        "window_batch": args.window_batch,
        "attn": args.attn,
    }
    prog_re = re.compile(r"\[eval_uem_dd\]\s+(\d+)/(\d+)\s+done\s+\(last=([0-9.]+)\s+ms,\s+wins=(\d+)\)")

    with ForgeRun(
        stage=args.stage,
        task_id=args.task_id,
        agent=args.agent,
        split=split_name,
        prereg_id=args.prereg_id,
        provenance=prov,
        config=cfg,
        mode=args.mode,
        tags=tuple(t for t in (f"group:{args.group}" if args.group else None,
                               f"precision:{args.precision}", "model:uem_dd",
                               f"window_batch:{args.window_batch}", f"attn:{args.attn}",
                               "parity-only" if args.max_frames is not None else None,
                               *tier_tags(split_name)) if t),
        stats_pid=proc.pid,
        stats_sampling_interval=5.0,
    ) as run:
        if args.mode != "disabled":
            try:
                run.run.define_metric("live/frames_done")
                run.run.define_metric("live/*", step_metric="live/frames_done")
            except Exception:
                pass
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            m = prog_re.search(line)
            if m and args.mode != "disabled":
                done_i, total_i = int(m.group(1)), int(m.group(2))
                last_ms_f, wins_i = float(m.group(3)), int(m.group(4))
                run.log({
                    "live/frames_done": done_i,
                    "live/progress_pct": round(100.0 * done_i / max(total_i, 1), 2),
                    "live/last_ms": last_ms_f,
                    "live/n_windows": wins_i,
                })
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"eval_uem_dd worker exited with code {rc}")
        data = json.loads(out_json.read_text(encoding="utf-8"))
        verify_worker_manifest_sha(data.get("manifest_sha256"), manifest_path, prov)  # audit #62 corr. 2
        try:
            run.run.config.update({
                "cache_meta": data.get("cache_meta"),
                "worker_git_sha": data.get("git_sha"),
                "worker_git_dirty": data.get("git_dirty"),
                "queue_job": data.get("queue_job"),
                "msda": data.get("msda"),
            }, allow_val_change=True)
        except Exception:
            pass
        run.finalize(
            n_evaluated=data["n_evaluated"],
            n_manifest=data["n_manifest"],
            metrics=data["metrics"],
            per_image=data["per_image"],
            per_component=data["per_component"],
            allow_nan_keys=_derive_allow_nan(data),
        )
        print(f"[eval_uem_dd] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
