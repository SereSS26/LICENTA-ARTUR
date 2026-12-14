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


def run_offline_worker(
    manifest_path: Path, track: str, worker_out: Path, max_frames: int | None, exact_pixel_metrics: bool = True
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

    # Load model with full provenance & PEP 578 offline guard
    runner = UEMDDRunner.load("cuda", apply_budget=True)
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
        scores = runner.score(img_rgb)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        llr_np = scores.llr.detach().float().cpu().numpy()
        score_min = min(score_min, float(np.min(llr_np)))
        score_max = max(score_max, float(np.max(llr_np)))
        latencies_ms.append(dt_ms)
        win_counts.append(int(scores.n_windows))
        per_image_extra[entry.image_id] = {"n_windows": int(scores.n_windows), "lat_ms": round(dt_ms, 2)}

        ev.add(entry.image_id, llr_np, lbl_hw)
        del scores, llr_np
        if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
            print(f"[eval_uem_dd] {idx + 1}/{len(items)} done (last={dt_ms:.1f} ms, wins={win_counts[-1]})", flush=True)

    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_reserved_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)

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
    })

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
        "metrics": metrics,
        "per_image": per_image,
        "per_component": payload["per_component"],
        "allow_nan_keys": sorted(payload.get("allow_nan_keys", ())),
        "provenance_runner": runner.provenance,
    }
    worker_out.parent.mkdir(parents=True, exist_ok=True)
    worker_out.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, indent=2), flush=True)
    return 0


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
    args = ap.parse_args()

    manifest_path = args.manifest if args.manifest.is_absolute() else (WS / args.manifest)
    if args.worker_out is not None:
        return run_offline_worker(
            manifest_path, args.track, args.worker_out, args.max_frames,
            exact_pixel_metrics=not args.no_exact_pixel_metrics,
        )

    if args.upload_only is not None:
        out_json = args.upload_only if args.upload_only.is_absolute() else (WS / args.upload_only)
    else:
        # Driver mode: run offline inference child, then upload online to CoreWeave Forge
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
        print(f"[eval_uem_dd] Running air-gapped GPU worker -> {out_json}", flush=True)
        proc = subprocess.run(cmd, cwd=str(WS))
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)

    data = json.loads(out_json.read_text(encoding="utf-8"))
    allow_nan = set(data.get("allow_nan_keys", ()))
    # Derive undefined recall_bin_* keys for empty bins (n_comp_bin_* == 0) if absent
    for k, v in data["metrics"].items():
        if k.startswith("n_comp_bin_") and v == 0:
            allow_nan.add("recall_bin_" + k[len("n_comp_bin_"):])
    from roadobs.inference.uem_dd import CKPT_DIR, DINO_PTH
    from roadobs.tracking import ForgeRun, collect_provenance

    prov = collect_provenance(
        ckpt_paths={
            "d_d": CKPT_DIR / "d_d.ckpt",
            "linear_segmentor": CKPT_DIR / "linear-segmentor.ckpt",
            "dinov2_vitb14_reg4": DINO_PTH,
        },
        manifest_path=manifest_path,
    )
    cfg = {
        "model": "UEM-D-D",
        "precision": "fp32",
        "track": args.track,
        "window": [518, 1036],
        "stride": [140, 140],
        "max_frames": args.max_frames,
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
    ) as run:
        run.finalize(
            n_evaluated=data["n_evaluated"],
            n_manifest=data["n_manifest"],
            metrics=data["metrics"],
            per_image=data["per_image"],
            per_component=data["per_component"],
            allow_nan_keys=allow_nan,
        )
        print(f"[eval_uem_dd] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
