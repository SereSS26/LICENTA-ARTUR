#!/usr/bin/env python3
"""DEC-008 UEM D-D fast-mode profiler (GPU, via the queue only; EXPLORE splits only: RA-60 + DEV-synth).

Why: the fp32 upstream path costs ~0.87 s per 518x1036 window on this vGPU (RA 9 windows = 7.4 s, LaF / DEV-synth
45 windows = 39 s); bf16 autocast alone gave only 1.3-1.5x and failed the f1 parity bar on LaF-60 (-1.77 pp). Before
choosing a fast mode we measure, on a few frames, where the time goes (torch.profiler, upstream frame) and each
candidate against the fp32 upstream output of the *same* frames:

  upstream (reference)  | wb{1,3,9} naive fp32 | wb9 naive tf32 | wb9 naive bf16 | wb{1,9,15,45} sdpa fp32 | wb9 sdpa bf16

Per mode: warm-up 1 frame, synchronized latency per frame, peak VRAM, max / mean |d llr| vs reference, sem_argmax
agreement. OOM is caught per mode and reported (negative result). No score map is written; output = one JSON in
results/debug/ (git-ignored). Parity on full splits is decided afterwards by eval_uem_dd.py --window-batch/--attn.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "scripts"))
sys.dont_write_bytecode = True

MODES: list[dict[str, Any]] = [
    {"name": "wb1_naive_fp32", "k": 1, "attn": "naive", "prec": "fp32"},
    {"name": "wb3_naive_fp32", "k": 3, "attn": "naive", "prec": "fp32"},
    {"name": "wb9_naive_fp32", "k": 9, "attn": "naive", "prec": "fp32"},
    {"name": "wb9_naive_tf32", "k": 9, "attn": "naive", "prec": "tf32"},
    {"name": "wb9_naive_bf16", "k": 9, "attn": "naive", "prec": "bf16"},
    {"name": "wb1_sdpa_fp32", "k": 1, "attn": "sdpa", "prec": "fp32"},
    {"name": "wb9_sdpa_fp32", "k": 9, "attn": "sdpa", "prec": "fp32"},
    {"name": "wb15_sdpa_fp32", "k": 15, "attn": "sdpa", "prec": "fp32"},
    {"name": "wb45_sdpa_fp32", "k": 45, "attn": "sdpa", "prec": "fp32"},
    {"name": "wb9_sdpa_bf16", "k": 9, "attn": "sdpa", "prec": "bf16"},
]


def _frames(manifest: Path, n: int) -> tuple[str, list[tuple[str, Any]]]:
    from eval_uem_dd import sha256_file
    from roadobs.governance import GovernanceError, check_manifest_identity
    from roadobs.inference.uem_dd import read_image_rgb

    m = json.loads(manifest.read_text(encoding="utf-8"))
    try:  # audit #63 corr. 2: frame-level identity (renamed / copied CONFIRM or FINAL frames), not only the label
        ident = check_manifest_identity(manifest, m["split"])
    except GovernanceError as exc:
        raise SystemExit(f"profiler: manifest identity refused: {exc}") from exc
    if ident["manifest_tier"] != "EXPLORE":
        raise SystemExit(f"profiler is EXPLORE-only; {m['split']} is {ident['manifest_tier']}")
    out = []
    for it in m["items"][:n]:
        p = WS / it["image"]
        if sha256_file(p) != it["sha256"]:
            raise RuntimeError(f"image sha mismatch {it['image_id']}")
        out.append((it["image_id"], read_image_rgb(p)))
    return m["split"], out


def _profile_one(runner: Any, img: Any) -> dict[str, Any]:
    import torch
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        runner.score(img)
        torch.cuda.synchronize()
    wall = (time.perf_counter() - t0) * 1000.0
    ka = prof.key_averages()
    dev_attr = "self_device_time_total" if hasattr(ka[0], "self_device_time_total") else "self_cuda_time_total"
    rows = sorted(ka, key=lambda e: getattr(e, dev_attr), reverse=True)[:20]
    tot_dev = sum(getattr(e, dev_attr) for e in ka) / 1000.0
    tot_cpu = sum(e.self_cpu_time_total for e in ka) / 1000.0
    return {"wall_ms_profiled": wall, "sum_self_device_ms": tot_dev, "sum_self_cpu_ms": tot_cpu,
            "top_device_ops": [{"op": e.key, "self_device_ms": getattr(e, dev_attr) / 1000.0, "calls": e.count,
                                "self_cpu_ms": e.self_cpu_time_total / 1000.0} for e in rows]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=WS / "manifests/road_anomaly_60.json")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--manifest2", type=Path, default=WS / "manifests/dev_synth_v1.json")
    ap.add_argument("--frames2", type=int, default=2)
    ap.add_argument("--out-json", type=Path, default=WS / "results/debug/profile_uem_fast.json")
    args = ap.parse_args()

    os.environ["WANDB_MODE"] = "disabled"
    import numpy as np
    import torch

    from roadobs.inference import uem_fast
    from roadobs.inference.uem_dd import UEMDDRunner

    split1, f1 = _frames(args.manifest, args.frames)
    split2, f2 = _frames(args.manifest2, args.frames2)
    frames = [(split1, i, im) for i, im in f1] + [(split2, i, im) for i, im in f2]

    runner = UEMDDRunner.load("cuda", apply_budget=True)
    out: dict[str, Any] = {"splits": [split1, split2], "n_frames": len(frames), "window": list(runner.window),
                           "stride": list(runner.stride), "git_sha": os.environ.get("ROADOBS_GIT_SHA"),
                           "git_dirty": os.environ.get("ROADOBS_GIT_DIRTY"), "queue_job": os.environ.get("ROADOBS_JOB_ID"),
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "vram_fraction": runner.provenance.get("vram_fraction")}

    # reference: upstream fp32 path (warm-up on frame 0, then every frame)
    runner.score(frames[0][2])
    ref: dict[str, Any] = {}
    lat_ref: list[float] = []
    torch.cuda.reset_peak_memory_stats()
    for split, iid, im in frames:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s = runner.score(im)
        torch.cuda.synchronize()
        lat_ref.append((time.perf_counter() - t0) * 1000.0)
        ref[iid] = (s.llr.clone(), s.sem_argmax.clone(), int(s.n_windows))
        del s
    out["reference"] = {"lat_ms": lat_ref, "n_windows": [ref[i][2] for _, i, _ in frames],
                        "vram_peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30}
    print(f"[profile] reference lat_ms {[round(x) for x in lat_ref]}", flush=True)

    out["profile_upstream_frame0"] = _profile_one(runner, frames[0][2])
    out["profile_upstream_frame_last"] = _profile_one(runner, frames[-1][2])
    print(json.dumps(out["profile_upstream_frame0"]["top_device_ops"][:8], indent=0)[:2000], flush=True)

    results = []
    for md in MODES:
        r: dict[str, Any] = dict(md)
        uem_fast.uninstall_sdpa(runner.model)
        if md["attn"] == "sdpa":
            r["n_sdpa"] = uem_fast.install_sdpa(runner.model)
        # only the matmul flag differs from upstream defaults (cudnn.allow_tf32 keeps torch's default, as upstream)
        torch.backends.cuda.matmul.allow_tf32 = md["prec"] == "tf32"
        amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if md["prec"] == "bf16" else None
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            def run(im: Any) -> Any:
                if amp is None:
                    return uem_fast.score_batched(runner, im, md["k"])
                with amp():
                    return uem_fast.score_batched(runner, im, md["k"])

            run(frames[0][2])  # warm-up
            lat, dmax, dmean, agree = [], [], [], []
            for split, iid, im in frames:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                s = run(im)
                torch.cuda.synchronize()
                lat.append((time.perf_counter() - t0) * 1000.0)
                d = (s.llr - ref[iid][0]).abs()
                dmax.append(float(d.max()))
                dmean.append(float(d.mean()))
                agree.append(float((s.sem_argmax == ref[iid][1]).float().mean()))
                del s, d
            r.update({"status": "ok", "lat_ms": lat, "speedup_vs_ref": [a / b for a, b in zip(lat_ref, lat)],
                      "max_abs_dllr": dmax, "mean_abs_dllr": dmean, "sem_argmax_agree": agree,
                      "vram_peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
                      "vram_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30})
        except torch.cuda.OutOfMemoryError as e:
            r.update({"status": "oom", "error": str(e)[:300]})
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001 - report every failing candidate, keep profiling the others
            r.update({"status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        print(f"[profile] {md['name']}: {r.get('status')} lat {[round(x) for x in r.get('lat_ms', [])]} "
              f"speedup {[round(x, 2) for x in r.get('speedup_vs_ref', [])]} dmax {r.get('max_abs_dllr')}", flush=True)
        results.append(r)
    uem_fast.uninstall_sdpa(runner.model)
    torch.backends.cuda.matmul.allow_tf32 = False
    out["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
    out["modes"] = results
    out["llr_ref_abs_p99"] = float(np.percentile(np.concatenate(
        [ref[i][0].abs().flatten()[::97].float().cpu().numpy() for _, i, _ in frames]), 99))
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"[profile] wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
