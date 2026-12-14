#!/usr/bin/env python3
"""Iter #6 (pre-G0-07d) smoke test of ``roadobs.inference.uem_dd`` on ONE Road Anomaly frame. Run ONLY via the queue.

Frame: index 0 of the upstream ``data/RoadAnomaly/RoadAnomaly_jpg/frame_list.json``, chosen by position before any
run. The sha256 of the image, the label and ``frame_list.json`` are recorded (the G0-07c manifests do not exist yet).
Road Anomaly is the G1 parity set, not HOLDOUT. Nothing here is tuned, and the per-frame metrics are not results.

Pre-registered gates (written BEFORE the first submit; the exit code depends ONLY on S0-S4):
  S0  third_party/ untouched after the run: ``git status --porcelain --ignored`` is empty in all 4 repos.
  S1  queue context: ROADOBS_JOB_ID is set and the parent process is ``gpu_queue_runner.py``.
  S2  ``UEMDDRunner.load("cuda")`` returns (it raises on any load guard) and its provenance shows:
      state_dict == d_d bit-exact, DINOv2 from the pinned hub, no module from ~/.cache/torch/hub, DINOv2 tree
      digest == pin before and after with no __pycache__, VRAM fraction <= $ROADOBS_CUDA_MEM_FRACTION, and the
      device name contains "H200".
  S3  output contract on the GPU: ``score()`` returns (it raises on shape, dtype, non-finite values or a window-count
      mismatch), the 4 maps are float32 at the label's (H, W), and n_windows == 9 (720x1280, window 518x1036,
      stride 140).
  S4  weak sanity on that frame, not a performance claim: AUROC(llr) > 0.5 AND AP(llr) > anomaly prevalence
      (label==1 among non-ignored pixels). Catches an inverted, garbage or misaligned score map.
Diagnostics (recorded, NOT gates):
  D1  CPU fp32 reference: a separate CPU-loaded runner scores the same frame BEFORE any CUDA init. Records max|GPU-CPU|
      per map and AP/AUROC/FPR95 on CPU vs GPU llr. GPU convs use cuDNN TF32 by torch default (as upstream did).
  D2  GPU repeat: pass 2 vs pass 1, bit-exact flag and max|delta|.
  D3  pass 1 (cold) and pass 2 (warm) wall time with torch.cuda.synchronize. NOT a latency result (ABAB comes later).
  D4  peak VRAM allocated / reserved during scoring.
  D5  per-frame AP / AUROC / FPR95 for upstream's three score families: llr, ood, -idd_max_logit.
Score maps stay in memory (AGENTS.md §1.3). Record: ``results/g0/uem_dd_smoke_1frame.json``.

    python scripts/gpu_queue_runner.py submit --prio P2 --agent claude --task G0-07d-uem-dd-smoke-1frame \
        --prereg-id G0 --timeout-min 20 --env PYTHONPATH=src -- .venv/bin/python -B scripts/smoke_uem_dd_1frame.py
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")

import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
OUT = WS / "results/g0/uem_dd_smoke_1frame.json"
RA_ROOT = WS / "data/RoadAnomaly/RoadAnomaly_jpg"
EXPECTED_WINDOWS = 9


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def third_party_status() -> dict[str, int]:
    return {d.name: len(subprocess.run(["git", "status", "--porcelain", "--ignored"], cwd=d, capture_output=True,
                                       text=True, check=False).stdout.splitlines())
            for d in sorted((WS / "third_party").iterdir()) if d.is_dir()}


def frame_metrics(scores: dict, label, ignore_index: int) -> dict[str, dict[str, float]]:
    """Upstream metric classes (torchmetrics AUROC / AveragePrecision, UEM FPR95) on one frame, on CPU."""
    from modeling.modules.metrics import FPR95
    from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision

    out = {}
    for name, s in scores.items():
        s = s.detach().float().cpu()
        m = {}
        for key, metric in (("AP", BinaryAveragePrecision(ignore_index=ignore_index)),
                            ("AUROC", BinaryAUROC(ignore_index=ignore_index)), ("FPR95", FPR95(ignore_index=ignore_index))):
            metric.update(s, label)
            m[key] = float(metric.compute())
        out[name] = m
    return out


def main() -> int:
    t0 = time.time()
    rec: dict = {"job_id": os.environ.get("ROADOBS_JOB_ID"), "prio": os.environ.get("ROADOBS_PRIO"),
                 "git_sha": os.environ.get("ROADOBS_GIT_SHA"), "git_dirty": os.environ.get("ROADOBS_GIT_DIRTY"),
                 "utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "script_sha256": sha256(Path(__file__)),
                 "runner_sha256": sha256(WS / "src/roadobs/inference/uem_dd.py"),
                 "ckpt_io_sha256": sha256(WS / "src/roadobs/ckpt_io.py"),
                 "offline_sha256": sha256(WS / "src/roadobs/offline.py")}
    print(f"[smoke] script_sha256={rec['script_sha256']} runner_sha256={rec['runner_sha256']}", flush=True)
    gates: dict[str, bool] = {"S0": False, "S1": False, "S2": False, "S3": False, "S4": False}

    # S1: queue context
    ppid = os.getppid()
    parent_cmd = Path(f"/proc/{ppid}/cmdline").read_bytes().split(b"\0")
    rec["S1"] = {"parent_pid": ppid, "parent_is_queue_runner": any(b"gpu_queue_runner.py" in c for c in parent_cmd)}
    gates["S1"] = bool(rec["job_id"]) and rec["S1"]["parent_is_queue_runner"]

    # frame (index 0 of upstream frame_list.json) + label exactly as upstream RoadAnomaly.__getitem__
    import numpy as np

    from roadobs.inference.uem_dd import UEMDDRunner, read_image_rgb

    frame_list = RA_ROOT / "frame_list.json"
    name = json.loads(frame_list.read_text())[0]
    img_path = RA_ROOT / "frames" / name
    lbl_path = RA_ROOT / "frames" / (name[:-4] + ".labels") / "labels_semantic.png"
    image = read_image_rgb(img_path)
    label_np = read_image_rgb(lbl_path)[:, :, 0].copy()
    label_np[label_np == 2] = 1
    rec["frame"] = {"index": 0, "name": name, "image_sha256": sha256(img_path), "label_sha256": sha256(lbl_path),
                    "frame_list_sha256": sha256(frame_list), "hw": list(image.shape[:2]),
                    "label_values": sorted(int(v) for v in np.unique(label_np))}

    import torch

    label = torch.from_numpy(label_np).long()
    try:
        # D1: CPU fp32 reference BEFORE any CUDA initialisation
        tc = time.time()
        cpu_runner = UEMDDRunner.load("cpu")
        cpu_scores = cpu_runner.score(image)
        rec["D1_cpu"] = {"load_s": cpu_runner.provenance["load_total_s"], "score_s": round(time.time() - tc, 1),
                         "n_windows": cpu_scores.n_windows, "cuda_initialized_after_cpu": torch.cuda.is_initialized()}
        cpu_maps = {k: getattr(cpu_scores, k) for k in ("llr", "ood", "idd_max_logit", "idd_under_ood")}
        del cpu_runner, cpu_scores

        # S2: CUDA runner through the public API (applies the queue's VRAM cap before moving the model)
        runner = UEMDDRunner.load("cuda")
        p = runner.provenance
        cap = float(os.environ.get("ROADOBS_CUDA_MEM_FRACTION", "1.0"))
        rec["S2"] = dict(p)
        gates["S2"] = bool(
            p["state_dict_eq_d_d"] and p["dinov2_from_pinned_hub"] and not p["modules_from_user_hub"]
            and p["dinov2_tree_pre"]["pycache"] == [] and p["dinov2_tree_post"] == p["dinov2_tree_pre"]
            and p["vram_fraction"] is not None and p["vram_fraction"] <= cap + 1e-9 and "H200" in p.get("gpu_name", ""))

        # S3 + D2/D3/D4: two GPU passes
        dev = runner.device
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        times, passes = [], []
        for _ in range(2):
            ts = time.perf_counter()
            s = runner.score(image)
            torch.cuda.synchronize(dev)
            times.append(round((time.perf_counter() - ts) * 1e3, 1))
            passes.append(s)
        g1, g2 = passes
        gpu_maps = {k: getattr(g1, k) for k in cpu_maps}
        rec["S3"] = {"n_windows": g1.n_windows, "shapes": {k: list(v.shape) for k, v in gpu_maps.items()},
                     "dtypes": sorted({str(v.dtype) for v in gpu_maps.values()}), "label_hw": list(label.shape)}
        gates["S3"] = bool(g1.n_windows == EXPECTED_WINDOWS
                           and all(tuple(v.shape) == tuple(label.shape) for v in gpu_maps.values())
                           and rec["S3"]["dtypes"] == ["torch.float32"])
        rec["D2_gpu_repeat"] = {k: {"bitexact": bool(torch.equal(getattr(g1, k), getattr(g2, k))),
                                    "max_abs": float((getattr(g1, k) - getattr(g2, k)).abs().max())} for k in cpu_maps}
        rec["D3_wall_ms"] = {"pass1_cold": times[0], "pass2_warm": times[1], "note": "not a latency result"}
        rec["D4_vram_gib"] = {"peak_alloc": round(torch.cuda.max_memory_allocated(dev) / 2**30, 3),
                              "peak_reserved": round(torch.cuda.max_memory_reserved(dev) / 2**30, 3)}

        # S4 + D5 + D1 comparison
        ign = runner.ignore_index
        valid = label != ign
        prevalence = float((label[valid] == 1).float().mean())
        fam = lambda m: {"llr": m["llr"], "ood": m["ood"], "neg_idd_max_logit": -m["idd_max_logit"]}  # noqa: E731
        rec["D5_gpu_metrics"] = frame_metrics(fam(gpu_maps), label, ign)
        rec["D1_cpu"]["metrics"] = frame_metrics(fam(cpu_maps), label, ign)
        rec["D1_cpu"]["max_abs_gpu_minus_cpu"] = {k: float((gpu_maps[k].cpu() - cpu_maps[k]).abs().max())
                                                  for k in cpu_maps}
        rec["D1_cpu"]["llr_range_cpu"] = [float(cpu_maps["llr"].min()), float(cpu_maps["llr"].max())]
        m = rec["D5_gpu_metrics"]["llr"]
        rec["S4"] = {"prevalence": prevalence, "AP_llr": m["AP"], "AUROC_llr": m["AUROC"]}
        gates["S4"] = m["AUROC"] > 0.5 and m["AP"] > prevalence
    except Exception as e:  # recorded; failing gates stay False
        rec["error"] = f"{type(e).__name__}: {e}"[:2000]
        rec["traceback"] = traceback.format_exc()[-4000:]
        if isinstance(e, torch.cuda.OutOfMemoryError):
            rec["oom"] = True

    rec["third_party_status"] = third_party_status()
    gates["S0"] = all(v == 0 for v in rec["third_party_status"].values()) and len(rec["third_party_status"]) == 4
    rec["gates"] = gates
    rec["all_ok"] = all(gates.values())
    rec["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, indent=2, default=str) + "\n")
    print(json.dumps({"gates": gates, "all_ok": rec["all_ok"], "seconds": rec["seconds"], "error": rec.get("error"),
                      "S4": rec.get("S4"), "D1_max_abs": rec.get("D1_cpu", {}).get("max_abs_gpu_minus_cpu"),
                      "D3": rec.get("D3_wall_ms"), "D4": rec.get("D4_vram_gib"), "out": str(OUT)}, indent=1),
          flush=True)
    return 0 if rec["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
