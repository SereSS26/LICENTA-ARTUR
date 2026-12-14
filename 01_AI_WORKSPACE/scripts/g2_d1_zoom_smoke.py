#!/usr/bin/env python3
"""G2 / D1 infrastructure smoke: exactness of ``roadobs.method.zoom_oracle`` before the multi-hour D1 runs.

Checks (all must hold for ``all_ok``):

* CPU, ``readback_selftest``: for random ROI boxes and z in {0.51, 1.5, 2}, the bilinear read-back of a zoomed map
  that is NaN outside ``readback_bbox`` equals the full read-back on the native ROI box (support claim).
* GPU, per frame:
  - ``z1_replay_vs_upstream``: ``windowed_llr`` over ALL windows at z=1 vs ``UEMDDRunner.score`` (upstream
    ``sliding_window_inference``): max |delta| over ALL pixels must be exactly 0;
  - ``z1_roi_vs_upstream``: ROI window subset at z=1: max |delta| on ``label != 255`` must be exactly 0;
  - ``z{z}_roi_vs_full``: ROI subset vs exhaustive zoom at each requested z: max |delta| on the ROI must be 0.
* CPU, ``roi_cost``: number of upstream windows (exhaustive vs ROI subset) for every frame of the manifest at
  z in {1, 1.5, 2}, i.e. the exact D1 compute bill.

Two processes like ``eval_uem_dd.py``: the worker (network guard on, no Forge) writes a JSON, the driver uploads
it to Forge (``stage=debug``, tags ``diagnostic:D1``, ``smoke``). No score map is written to disk.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

COST_ZOOMS = (1.0, 1.5, 2.0)
SELFTEST_ZOOMS = (0.51, 1.5, 2.0)
_LEGACY_KEY = re.compile(r"^(lat_ms_(?:full|roi))_z\d+\.\d+$")  # worker @ e804e84 put float z in the key


def normalize_key(k: str) -> str:
    """Per-frame row keys must not depend on z (Forge tables need one column set)."""
    m = _LEGACY_KEY.match(k)
    return f"{m.group(1)}_zz" if m else k


def sha256_hex(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def readback_selftest(n_trials: int = 200, seed: int = 0) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F

    from roadobs.method.zoom_oracle import readback_bbox, zoom_hw

    rng = np.random.default_rng(seed)
    h, w = 64, 128
    worst = 0.0
    n_bad = 0
    for t in range(n_trials):
        z = SELFTEST_ZOOMS[t % len(SELFTEST_ZOOMS)]
        hz, wz = zoom_hw(h, w, z)
        y0 = int(rng.integers(0, h - 1)); y1 = int(rng.integers(y0 + 1, h + 1))
        x0 = int(rng.integers(0, w - 1)); x1 = int(rng.integers(x0 + 1, w + 1))
        a = torch.from_numpy(rng.standard_normal((hz, wz)).astype(np.float32))
        by0, by1, bx0, bx1 = readback_bbox((y0, y1, x0, x1), (h, w), (hz, wz))
        b = torch.full_like(a, float("nan"))
        b[by0:by1, bx0:bx1] = a[by0:by1, bx0:bx1]
        ra = F.interpolate(a[None, None], size=(h, w), mode="bilinear", align_corners=False, antialias=False)[0, 0]
        rb = F.interpolate(b[None, None], size=(h, w), mode="bilinear", align_corners=False, antialias=False)[0, 0]
        d = (ra[y0:y1, x0:x1] - rb[y0:y1, x0:x1]).abs()
        if not bool(torch.isfinite(d).all()):
            n_bad += 1
            continue
        worst = max(worst, float(d.max()))
    return {"n_trials": n_trials, "n_nonfinite": n_bad, "max_abs_diff": worst, "ok": n_bad == 0 and worst == 0.0}


def roi_cost(raw_manifest: dict[str, Any], window: tuple[int, int], stride: tuple[int, int]) -> dict[str, Any]:
    import numpy as np

    from eval_uem_dd import load_label, sha256_file
    from roadobs.method.zoom_oracle import roi_window_subset

    remap = raw_manifest.get("label_remap", {})
    per_z: dict[str, dict[str, list[int]]] = {str(z): {"full": [], "roi": []} for z in COST_ZOOMS}
    for it in raw_manifest["items"]:
        lp = WS / it["label"]
        if sha256_file(lp) != it["label_sha256"]:
            raise RuntimeError(f"label SHA-256 mismatch: {it['image_id']}")
        lbl = load_label(lp, remap)
        for z in COST_ZOOMS:
            sel, n_full, _ = roi_window_subset(lbl, z, window, stride)
            per_z[str(z)]["full"].append(n_full)
            per_z[str(z)]["roi"].append(len(sel))
    out: dict[str, Any] = {"n_frames": len(raw_manifest["items"])}
    for z, d in per_z.items():
        full, roi = np.array(d["full"]), np.array(d["roi"])
        out[z] = {"win_full_total": int(full.sum()), "win_roi_total": int(roi.sum()),
                  "win_full_mean": float(full.mean()), "win_roi_mean": float(roi.mean()),
                  "win_roi_min": int(roi.min()), "win_roi_max": int(roi.max()),
                  "roi_saving": float(1 - roi.sum() / full.sum())}
    return out


def run_worker(args: argparse.Namespace) -> int:
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    sys.dont_write_bytecode = True
    manifest_path = args.manifest if args.manifest.is_absolute() else WS / args.manifest
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    res: dict[str, Any] = {"manifest": str(manifest_path.relative_to(WS)), "split": raw["split"],
                           "image_ids": args.image_ids, "zooms": args.zooms}

    t0 = time.time()
    res["readback_selftest"] = readback_selftest()
    res["roi_cost"] = roi_cost(raw, (518, 1036), (140, 140))
    res["cpu_s"] = round(time.time() - t0, 1)
    print(json.dumps({k: res[k] for k in ("readback_selftest", "roi_cost")}, indent=2), flush=True)
    if args.cpu_only:
        res["frames"] = []
        res["all_ok"] = bool(res["readback_selftest"]["ok"])
        args.worker_out.parent.mkdir(parents=True, exist_ok=True)
        args.worker_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return 0 if res["all_ok"] else 1

    import numpy as np
    import torch

    from eval_uem_dd import load_label, sha256_file
    from roadobs.inference.uem_dd import UEMDDRunner, read_image_rgb, upstream_windows
    from roadobs.method.zoom_oracle import windowed_llr, zoom_score

    items = {it["image_id"]: it for it in raw["items"]}
    if len(args.zooms) != len(args.image_ids):
        raise SystemExit("--zooms must give one zoom per --image-ids entry")
    runner = UEMDDRunner.load("cuda", apply_budget=True)
    if (runner.window, runner.stride) != ((518, 1036), (140, 140)):
        raise RuntimeError(f"unexpected window/stride {runner.window}/{runner.stride}")
    torch.cuda.reset_peak_memory_stats()

    def timed(fn: Any) -> tuple[Any, float]:
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        return out, (time.perf_counter() - t) * 1000.0

    frames = []
    for image_id, z in zip(args.image_ids, args.zooms):
        it = items[image_id]
        ip, lp = WS / it["image"], WS / it["label"]
        if sha256_file(ip) != it["sha256"] or sha256_file(lp) != it["label_sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {image_id}")
        img = read_image_rgb(ip)
        lbl = load_label(lp, raw.get("label_remap", {}))
        roi = torch.from_numpy(lbl != 255).to(runner.device)
        h, w = lbl.shape
        fr: dict[str, Any] = {"image_id": image_id, "seq_id": it["seq_id"], "hw": [h, w], "z": z,
                              "roi_frac": float(roi.float().mean())}

        ref, fr["lat_ms_upstream_z1"] = timed(lambda: runner.score(img))
        with torch.inference_mode():
            x = runner.transform(image=img)["image"].unsqueeze(0).to(runner.device)
            n_all = len(upstream_windows(h, w, runner.window, runner.stride))
            (rep, cov, n_rep), fr["lat_ms_replay_z1"] = timed(lambda: windowed_llr(runner, x, (h, w), range(n_all)))
            del x
        fr["n_windows_z1"] = [ref.n_windows, n_rep]
        fr["z1_replay_vs_upstream_maxabs"] = float((rep - ref.llr).abs().max()) if bool(cov.all()) else float("inf")
        fr["z1_replay_bitexact"] = bool(cov.all()) and bool(torch.equal(rep, ref.llr))

        r1, fr["lat_ms_roi_z1"] = timed(lambda: zoom_score(runner, img, 1.0, roi_label=lbl))
        fr["n_windows_roi_z1"] = r1.n_windows
        fr["z1_roi_vs_upstream_maxabs"] = float((r1.llr - ref.llr)[roi].abs().max())

        fz, fr["lat_ms_full_zz"] = timed(lambda: zoom_score(runner, img, z))
        rz, fr["lat_ms_roi_zz"] = timed(lambda: zoom_score(runner, img, z, roi_label=lbl))
        fr["hw_zoom"] = list(fz.hw_zoom)
        fr["n_windows_full_z"], fr["n_windows_roi_z"] = fz.n_windows, rz.n_windows
        fr["n_filled_native_roi_mode"], fr["n_filled_in_roi"] = rz.n_filled_native, rz.n_filled_in_roi
        fr["zz_roi_vs_full_maxabs"] = float((rz.llr - fz.llr)[roi].abs().max())
        fr["llr_roi_z1"] = [float(ref.llr[roi].min()), float(ref.llr[roi].mean()), float(ref.llr[roi].max())]
        fr["llr_roi_zz"] = [float(fz.llr[roi].min()), float(fz.llr[roi].mean()), float(fz.llr[roi].max())]
        fr["ok"] = (fr["z1_replay_bitexact"] and fr["z1_roi_vs_upstream_maxabs"] == 0.0
                    and fr["zz_roi_vs_full_maxabs"] == 0.0 and rz.n_filled_in_roi == 0
                    and fz.n_windows == fz.n_windows_full and r1.n_windows <= n_all and rz.n_windows <= fz.n_windows)
        frames.append(fr)
        print(json.dumps(fr), flush=True)
        del ref, rep, cov, r1, fz, rz, roi

    res["frames"] = frames
    res["vram_peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    res["vram_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2 ** 30
    res["provenance_runner"] = runner.provenance
    res["all_ok"] = bool(res["readback_selftest"]["ok"] and all(f["ok"] for f in frames))
    args.worker_out.parent.mkdir(parents=True, exist_ok=True)
    args.worker_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_ok": res["all_ok"], "vram_peak_alloc_gib": res["vram_peak_alloc_gib"]}), flush=True)
    return 0 if res["all_ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=Path("manifests/laf_train_g2_stride5_229.json"))
    ap.add_argument("--image-ids", nargs="+", default=["11_Parkplatz_Flugfeld_000000_000030",
                                                       "01_Hanns_Klemm_Str_45_000000_000110"])
    ap.add_argument("--zooms", nargs="+", type=float, default=[2.0, 1.5])
    ap.add_argument("--task-id", default="G2-D1-zoom-smoke")
    ap.add_argument("--stage", default="debug", choices=("smoke", "debug"))
    ap.add_argument("--agent", default="claude")
    ap.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    ap.add_argument("--cpu-only", action="store_true", help="only the CPU self-test + ROI cost table (no model)")
    ap.add_argument("--worker-out", type=Path, default=None, help="internal: worker mode")
    ap.add_argument("--upload-only", type=Path, default=None,
                    help="upload an existing worker JSON (no model, no GPU); pass --worker-git-sha/--worker-job")
    ap.add_argument("--worker-git-sha", default=None)
    ap.add_argument("--worker-job", default=None)
    args = ap.parse_args()

    if args.worker_out is not None:
        return run_worker(args)

    upload_cfg: dict[str, Any] = {}
    if args.upload_only is not None:
        out_json = args.upload_only if args.upload_only.is_absolute() else WS / args.upload_only
        data = json.loads(out_json.read_text(encoding="utf-8"))
        rc = 0 if data["all_ok"] else 1
        upload_cfg = {"upload_only": True, "worker_json_sha256": sha256_hex(out_json),
                      "worker_git_sha": args.worker_git_sha, "worker_queue_job": args.worker_job}
    else:
        out_json = WS / "results" / args.stage / f"{args.task_id}.json"
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--manifest", str(args.manifest),
               "--image-ids", *args.image_ids, "--zooms", *map(str, args.zooms), "--worker-out", str(out_json)]
        if args.cpu_only:
            cmd.append("--cpu-only")
        rc = subprocess.run(cmd, cwd=str(WS)).returncode
        if not out_json.exists():
            raise SystemExit(rc or 1)
        data = json.loads(out_json.read_text(encoding="utf-8"))
    if args.mode == "disabled":
        return rc

    from roadobs.inference.uem_dd import CKPT_DIR, DINO_PTH
    from roadobs.tracking import ForgeRun, collect_provenance

    manifest_path = args.manifest if args.manifest.is_absolute() else WS / args.manifest
    prov = collect_provenance(ckpt_paths={"d_d": CKPT_DIR / "d_d.ckpt",
                                          "linear_segmentor": CKPT_DIR / "linear-segmentor.ckpt",
                                          "dinov2_vitb14_reg4": DINO_PTH}, manifest_path=manifest_path)
    metrics: dict[str, Any] = {"all_ok": float(data["all_ok"]), "worker_rc": rc,
                               "selftest_ok": float(data["readback_selftest"]["ok"])}
    for z, c in data["roi_cost"].items():
        if z == "n_frames":
            continue
        for k in ("win_full_total", "win_roi_total", "win_roi_mean", "roi_saving"):
            metrics[f"cost_z{z}_{k}"] = c[k]
    for k in ("vram_peak_alloc_gib", "vram_peak_reserved_gib"):
        if k in data:
            metrics[k] = data[k]
    rows = [{normalize_key(k): (json.dumps(v) if isinstance(v, list) else v) for k, v in f.items()}
            for f in data["frames"]]
    for f in data["frames"]:
        zt = f"{f['z']:g}".replace(".", "p")
        metrics[f"frame_ok_z{zt}"] = float(f["ok"])
        metrics[f"maxabs_roi_vs_full_z{zt}"] = f["zz_roi_vs_full_maxabs"]
        metrics[f"n_windows_roi_z{zt}"] = f["n_windows_roi_z"]
    metrics["maxabs_z1_replay_vs_upstream"] = max((f["z1_replay_vs_upstream_maxabs"] for f in data["frames"]),
                                                  default=float("nan"))
    cfg = {"diagnostic": "D1", "kind": "zoom-oracle-exactness-smoke", "image_ids": data["image_ids"],
           "zooms": data["zooms"], "img_interp": "cv2.INTER_LINEAR (z>1) / INTER_AREA (z<1)",
           "readback": "F.interpolate bilinear align_corners=False antialias=False", "window": [518, 1036],
           "stride": [140, 140], **upload_cfg}
    with ForgeRun(stage=args.stage, task_id=args.task_id, agent=args.agent, split=data["split"], prereg_id="G2",
                  provenance=prov, config=cfg, mode=args.mode,
                  tags=("diagnostic:D1", "smoke", f"all_ok:{data['all_ok']}")) as run:
        if rows:
            run.log_table("frames", rows)
        run.log_artifact_file(out_json, name=f"{args.task_id}-json", artifact_type="diagnostic")
        n = len(data["frames"])
        run.finalize(n_evaluated=n, n_manifest=n, metrics=metrics)
        print(f"[g2_d1_zoom_smoke] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
