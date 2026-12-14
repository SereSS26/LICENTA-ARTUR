#!/usr/bin/env python3
"""G2 / D1 Oracle-Resolution: sharded zoom runs of frozen UEM D-D on DEV, compact records, exact merge.

Subcommands
-----------
``plan``   CPU. Deterministic shard plan for zoom ``z``: whole sequences, contiguous in manifest order, balanced by
           the exact number of upstream windows each frame needs at ``z`` (ROI subset of
           ``roadobs.method.zoom_oracle``, or every window with ``--exhaustive``).
``shard``  GPU, only through ``scripts/gpu_queue_runner.py``. One shard: ``zoom_score`` then
           ``roadobs.frame_records.make_record`` on the stored threshold grid (-12.00 .. +4.00 step 0.25) plus the D0
           baseline threshold ``t*``; gzip-JSON records in ``results/g2/d1/<tag>/``; Forge run (stage ``g2``, tags
           ``diagnostic:D1``, ``oracle:upper-bound``, ``d1:shard``). No score map is written to disk.
``merge``  CPU. All shards of a tag: coverage == manifest (each frame exactly once, same z / grid / plan / code),
           pixel metrics, per-threshold segment curve, Forge run (``d1:merged``). The decision statistics of PREREG
           §D1 (``t_eq``, ``R_rec``, bootstrap) are deliberately NOT computed here: they come after ratification.
``smoke``  GPU, P2. Two DEV frames x z in {1, 2}:
           (a) records written and re-read through ``write_shard`` / ``read_shard`` / ``merge_shards`` give metrics
               identical to ``SMIYCEvaluator(fixed_thresh_p=t)`` for EVERY stored ``t`` (all segment keys, recall bins,
               per-component rows, AP / AUROC / FPR95 / best pixel F1);
           (b) at z = 1 and ``t*`` the records reproduce the rows of the D0 run (Forge ``m4n7g7dw``) for those frames
               exactly (component area + sIoU, ``fp_50`` / ``tp_50`` / ``n_pred_comp``, ``ap_image``).

Like ``eval_uem_dd.py``, GPU work runs in a worker subprocess (network guard on, Forge disabled) that writes JSON;
the parent uploads it to Forge (``--upload-only`` re-uploads an existing worker JSON without model or GPU).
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

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

DEFAULT_MANIFEST = Path("manifests/laf_train_g2_stride5_229.json")
D0_JSON = Path("results/g2/G2-D0-laf-stride5.json")
D0_JSON_SHA256 = "9d6cfbf46ffb13a486f2ea2b4bb404b00300934f43a4e994813cf9bfb82d21d4"  # G2-D0-audit.json parent_json_sha256
D0_RUN = "m4n7g7dw"
WINDOW, STRIDE = (518, 1036), (140, 140)
SEC_PER_WINDOW = 0.55          # measured 0.515 (z=2) .. 0.541 (z=1.5) s on server-cp05; rounded up for shard sizing
SMOKE_IDS = ("11_Parkplatz_Flugfeld_000001_000120", "06_Galgenbergstr_40_000001_000080")
SMOKE_ZOOMS = (1.0, 2.0)
REQUIRED_SUMMARY = ("AP", "FPR95", "f1_mean", "sIoU_gt", "PPV", "fp_per_frame", "recall_bin_50_256",
                    "recall_bin_256_1024", "recall_bin_1024_4096", "recall_bin_4096_inf")
CURVE_KEYS = ("fp_per_frame", "f1_mean", "f1_25", "f1_50", "f1_75", "tp_50", "fn_50", "fp_50", "sIoU_gt", "sIoU_pred",
              "PPV", "recall_bin_lt50", "recall_bin_50_256", "recall_bin_256_1024", "recall_bin_1024_4096",
              "recall_bin_4096_inf")


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def ws_path(p: Path) -> Path:
    return p if p.is_absolute() else WS / p


def ztag(z: float) -> str:
    return f"{z:g}".replace(".", "p")


def default_tag(z: float, exhaustive: bool) -> str:
    return f"z{ztag(z)}-{'full' if exhaustive else 'roi'}"


def load_t_star() -> tuple[float, dict[str, Any]]:
    """Baseline operating threshold t* = best pixel-F1 threshold of the D0 run (hash-pinned output)."""
    from roadobs.frame_records import sha256_file

    p = WS / D0_JSON
    sha = sha256_file(p)
    if sha != D0_JSON_SHA256:
        raise RuntimeError(f"{D0_JSON} sha256 {sha} != pinned {D0_JSON_SHA256} (D0 output changed?)")
    d0 = json.loads(p.read_text(encoding="utf-8"))
    return float(d0["metrics"]["thresh_p"]), {"t_star_source": str(D0_JSON), "t_star_source_sha256": sha,
                                              "t_star_run": D0_RUN}


def stored_thresholds(t_star: float) -> tuple[list[float], int]:
    from roadobs.frame_records import threshold_grid

    grid = threshold_grid()
    if t_star in grid:
        return grid, grid.index(t_star)
    return [*grid, t_star], len(grid)


def load_items(manifest: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw = json.loads(ws_path(manifest).read_text(encoding="utf-8"))
    return raw, raw["items"]


def frame_costs(raw: dict[str, Any], z: float, exhaustive: bool) -> dict[str, int]:
    """Exact number of upstream windows each frame needs at zoom z (labels SHA-256 checked)."""
    from eval_uem_dd import load_label, sha256_file
    from roadobs.method.zoom_oracle import roi_window_subset

    remap = raw.get("label_remap", {})
    cost: dict[str, int] = {}
    for it in raw["items"]:
        lp = WS / it["label"]
        if sha256_file(lp) != it["label_sha256"]:
            raise RuntimeError(f"label SHA-256 mismatch: {it['image_id']}")
        sel, n_full, _ = roi_window_subset(load_label(lp, remap), z, WINDOW, STRIDE)
        cost[it["image_id"]] = n_full if exhaustive else len(sel)
    return cost


def make_plan(raw: dict[str, Any], z: float, n_shards: int, exhaustive: bool,
              cost: dict[str, int] | None = None) -> dict[str, Any]:
    """Whole sequences, contiguous in manifest order; shard of a sequence = floor(n * cost midpoint / total)."""
    import hashlib

    if n_shards < 1:
        raise ValueError("n_shards must be >= 1")
    cost = cost if cost is not None else frame_costs(raw, z, exhaustive)
    seqs: list[str] = []
    for it in raw["items"]:
        if it["seq_id"] not in seqs:
            seqs.append(it["seq_id"])
    seq_cost = {s: sum(cost[it["image_id"]] for it in raw["items"] if it["seq_id"] == s) for s in seqs}
    total = sum(seq_cost.values())
    assign: dict[str, int] = {}
    cum = 0
    for s in seqs:
        assign[s] = min(n_shards - 1, int(n_shards * (cum + seq_cost[s] / 2) / total))
        cum += seq_cost[s]
    shards = []
    for k in range(n_shards):
        ids = [it["image_id"] for it in raw["items"] if assign[it["seq_id"]] == k]
        nw = sum(cost[i] for i in ids)
        shards.append({"shard_index": k, "seq_ids": [s for s in seqs if assign[s] == k], "image_ids": ids,
                       "n_frames": len(ids), "n_windows": nw, "est_hours": round(nw * SEC_PER_WINDOW / 3600, 2)})
    if sorted(i for s in shards for i in s["image_ids"]) != sorted(cost):
        raise AssertionError("shard plan does not cover the manifest exactly once")
    core = {"z": z, "mode": "exhaustive" if exhaustive else "roi-exact", "n_shards": n_shards,
            "shards": [s["image_ids"] for s in shards]}
    sha = hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()
    return {"z": z, "mode": core["mode"], "n_shards": n_shards, "n_windows_total": total,
            "est_hours_total": round(total * SEC_PER_WINDOW / 3600, 2), "sec_per_window": SEC_PER_WINDOW,
            "plan_sha256": sha, "shards": shards}


def summary_metrics(records: list[dict[str, Any]], t_index: int) -> tuple[dict[str, float], list[str]]:
    import numpy as np

    from roadobs.frame_records import pixel_metrics, segment_metrics_at

    m: dict[str, float] = {**pixel_metrics(records), **segment_metrics_at(records, t_index)}
    lat = np.asarray([r["lat_ms"] for r in records], dtype=np.float64)
    m.update({"lat_p50_ms": float(np.percentile(lat, 50)), "lat_p95_ms": float(np.percentile(lat, 95)),
              "lat_mean_ms": float(lat.mean()), "win_per_frame_mean": float(np.mean([r["n_windows"] for r in records])),
              "win_total": float(sum(r["n_windows"] for r in records)),
              "win_full_per_frame_mean": float(np.mean([r["n_windows_full"] for r in records])),
              "record_cpu_ms_mean": float(np.mean([r["record_cpu_ms"] for r in records]))})
    nan_keys = [k for k, v in m.items() if isinstance(v, float) and math.isnan(v)]
    return m, nan_keys


def curve_rows(records: list[dict[str, Any]], thresholds: list[float]) -> list[dict[str, Any]]:
    from roadobs.frame_records import segment_metrics_at

    rows = []
    for i, t in enumerate(thresholds):
        s = segment_metrics_at(records, i)
        rows.append({"t_index": i, "t": t, **{k: s[k] for k in CURVE_KEYS}})
    return rows


def per_image_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ("image_id", "seq_id", "z", "n_roi", "n_pos", "ap_image", "n_windows", "n_windows_full",
            "n_filled_native", "lat_ms", "record_cpu_ms")
    return [{k: r[k] for k in keys} | {"score_roi_max": r["score_roi"][2], "score_roi_mean": r["score_roi"][1]}
            for r in records]


def provenance(manifest: Path) -> Any:
    from roadobs.inference.uem_dd import CKPT_DIR, DINO_PTH
    from roadobs.tracking import collect_provenance

    return collect_provenance(ckpt_paths={"d_d": CKPT_DIR / "d_d.ckpt",
                                          "linear_segmentor": CKPT_DIR / "linear-segmentor.ckpt",
                                          "dinov2_vitb14_reg4": DINO_PTH}, manifest_path=ws_path(manifest))


# --------------------------------------------------------------------------------------
# GPU worker (shard and smoke share the per-frame scorer)
# --------------------------------------------------------------------------------------
def _worker_env() -> None:
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    sys.dont_write_bytecode = True


def _score_frame(runner: Any, it: dict[str, Any], remap: dict[str, int], z: float, exhaustive: bool,
                 thresholds: list[float]) -> tuple[dict[str, Any], Any, Any]:
    import torch

    from eval_uem_dd import load_label, sha256_file
    from roadobs.frame_records import make_record
    from roadobs.inference.uem_dd import read_image_rgb
    from roadobs.method.zoom_oracle import zoom_score

    ip, lp = WS / it["image"], WS / it["label"]
    if sha256_file(ip) != it["sha256"] or sha256_file(lp) != it["label_sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {it['image_id']}")
    img = read_image_rgb(ip)
    lbl = load_label(lp, remap)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    zs = zoom_score(runner, img, z, roi_label=None if exhaustive else lbl)
    torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0
    llr = zs.llr.detach().float().cpu().numpy()
    if zs.n_filled_in_roi != 0:
        raise RuntimeError(f"{it['image_id']}: {zs.n_filled_in_roi} ROI pixels not exact")
    rec = make_record(llr, lbl, thresholds, image_id=it["image_id"], seq_id=it["seq_id"])
    rec.update({"z": z, "hw_zoom": list(zs.hw_zoom), "n_windows": zs.n_windows, "n_windows_full": zs.n_windows_full,
                "n_filled_native": zs.n_filled_native, "lat_ms": round(lat_ms, 2)})
    return rec, llr, lbl


def _load_runner() -> Any:
    from roadobs.inference.uem_dd import UEMDDRunner

    runner = UEMDDRunner.load("cuda", apply_budget=True)
    if (tuple(runner.window), tuple(runner.stride)) != (WINDOW, STRIDE):
        raise RuntimeError(f"unexpected window/stride {runner.window}/{runner.stride}")
    return runner


def shard_worker(args: argparse.Namespace) -> int:
    _worker_env()
    import torch

    from roadobs.frame_records import write_shard
    from roadobs.tracking import git_state

    git_sha, git_dirty = git_state(WS)
    raw, items = load_items(args.manifest)
    t_star, t_src = load_t_star()
    thresholds, t_star_index = stored_thresholds(t_star)
    plan = make_plan(raw, args.z, args.num_shards, args.exhaustive)
    ids = plan["shards"][args.shard]["image_ids"]
    by_id = {it["image_id"]: it for it in items}
    runner = _load_runner()
    torch.cuda.reset_peak_memory_stats()
    records = []
    t_run = time.time()
    for n, iid in enumerate(ids, 1):
        rec, _, _ = _score_frame(runner, by_id[iid], raw.get("label_remap", {}), args.z, args.exhaustive, thresholds)
        records.append(rec)
        print(f"[d1 shard {args.shard}/{args.num_shards} z={args.z:g}] {n}/{len(ids)} {iid} wins={rec['n_windows']} "
              f"lat={rec['lat_ms'] / 1000:.1f}s rec={rec['record_cpu_ms'] / 1000:.1f}s "
              f"elapsed={(time.time() - t_run) / 60:.1f}min", flush=True)
    from roadobs.frame_records import sha256_file

    header = {"tag": args.tag, "z": args.z, "mode": plan["mode"], "thresholds": thresholds,
              "t_star": t_star, "t_star_index": t_star_index, **t_src,
              "manifest": str(args.manifest), "manifest_sha256": sha256_file(ws_path(args.manifest)),
              "plan_sha256": plan["plan_sha256"], "num_shards": args.num_shards, "shard_index": args.shard,
              "image_ids": ids, "worker_git_sha": git_sha, "worker_git_dirty": git_dirty,
              "worker_queue_job": os.environ.get("ROADOBS_JOB_ID"),
              "vram_peak_alloc_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
              "vram_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30,
              "wall_s": round(time.time() - t_run, 1), "provenance_runner": runner.provenance}
    shard_path = ws_path(args.out_dir) / args.tag / f"shard-{args.shard:02d}of{args.num_shards:02d}.json.gz"
    sha = write_shard(shard_path, header, records)
    out = {"kind": "shard", "shard_path": str(shard_path.relative_to(WS)), "shard_sha256": sha,
           **{k: v for k, v in header.items() if k not in ("thresholds", "image_ids", "provenance_runner")},
           "plan": {k: v for k, v in plan.items() if k != "shards"}, "all_ok": True}
    args.worker_out.parent.mkdir(parents=True, exist_ok=True)
    args.worker_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("shard_path", "shard_sha256", "wall_s", "vram_peak_alloc_gib")}), flush=True)
    return 0


def smoke_worker(args: argparse.Namespace) -> int:
    _worker_env()
    import torch

    import smiyc_wrapper as sw
    from roadobs.frame_records import (component_rows_at, frames_at, merge_shards, metrics_equal, pixel_metrics,
                                       read_shard, segment_metrics_at, sha256_file, write_shard)
    from roadobs.tracking import git_state

    git_sha, git_dirty = git_state(WS)
    raw, items = load_items(args.manifest)
    by_id = {it["image_id"]: it for it in items}
    t_star, t_src = load_t_star()
    thresholds, t_star_index = stored_thresholds(t_star)
    ids = list(args.image_ids)
    mini = [sw.ManifestEntry(i, by_id[i]["seq_id"]) for i in ids]
    res: dict[str, Any] = {"kind": "smoke", "image_ids": ids, "zooms": list(SMOKE_ZOOMS), "n_thresholds": len(thresholds),
                           "t_star": t_star, "t_star_index": t_star_index, **t_src, "worker_git_sha": git_sha,
                           "worker_git_dirty": git_dirty, "worker_queue_job": os.environ.get("ROADOBS_JOB_ID")}

    t0 = time.time()
    res["plans"] = {}
    for z in (1.0, 1.5, 2.0):
        cost = frame_costs(raw, z, False)
        p1 = make_plan(raw, z, 1, False, cost)
        n = max(1, math.ceil(p1["est_hours_total"] / args.max_shard_hours))
        p = make_plan(raw, z, n, False, cost)
        res["plans"][ztag(z)] = {"n_shards": n, "plan_sha256": p["plan_sha256"],
                                 "n_windows_total": p["n_windows_total"], "est_hours_total": p["est_hours_total"],
                                 "shards": [{k: s[k] for k in ("n_frames", "n_windows", "est_hours")}
                                            | {"n_seq": len(s["seq_ids"])} for s in p["shards"]]}
    res["plan_cpu_s"] = round(time.time() - t0, 1)
    print(json.dumps({"plans": res["plans"]}), flush=True)

    runner = _load_runner()
    torch.cuda.reset_peak_memory_stats()
    eval_keys = ["AP", "AUROC", "FPR95", "best_f1_pixel"]
    seg_keys: list[str] | None = None
    res["zoom"] = {}
    all_ok = True
    for z in SMOKE_ZOOMS:
        recs, maps = [], {}
        for iid in ids:
            rec, llr, lbl = _score_frame(runner, by_id[iid], raw.get("label_remap", {}), z, False, thresholds)
            recs.append(rec)
            maps[iid] = (llr, lbl)
            print(f"[d1 smoke z={z:g}] {iid} wins={rec['n_windows']}/{rec['n_windows_full']} "
                  f"lat={rec['lat_ms'] / 1000:.1f}s rec={rec['record_cpu_ms'] / 1000:.1f}s", flush=True)
        # (a) disk round trip through the production writer / reader / merger
        path = ws_path(args.out_dir) / "d1-smoke" / f"z{ztag(z)}" / "shard-00of01.json.gz"
        hdr = {"tag": "d1-smoke", "z": z, "mode": "roi-exact", "thresholds": thresholds, "t_star": t_star,
               "t_star_index": t_star_index, "manifest_sha256": sha256_file(ws_path(args.manifest)),
               "plan_sha256": "smoke", "num_shards": 1, "shard_index": 0, "worker_git_sha": git_sha}
        sha = write_shard(path, hdr, recs)
        merged = merge_shards([read_shard(path)], ids)
        pix = pixel_metrics(merged)
        n_bad_t, first_bad, n_comp_rows_bad = 0, None, 0
        t_ev = time.time()
        for i, t in enumerate(thresholds):
            ev = sw.SMIYCEvaluator(mini, sw.EvalConfig(track="obstacle", fixed_thresh_p=t, exact_pixel_metrics=False))
            for iid in ids:
                ev.add(iid, *maps[iid])
            r = ev.finalize()
            mine = {**pix, **segment_metrics_at(merged, i)}
            if seg_keys is None:
                seg_keys = sorted(k for k in mine if k not in pix)
            bad = metrics_equal(r.metrics, mine, eval_keys + seg_keys)
            if component_rows_at(merged, i) != r.per_component:
                n_comp_rows_bad += 1
                bad.append("per_component")
            if bad:
                n_bad_t += 1
                first_bad = first_bad or {"t": t, "keys": bad[:8]}
        zres: dict[str, Any] = {
            "shard_sha256": sha, "n_thresholds_checked": len(thresholds), "n_thresholds_mismatch": n_bad_t,
            "first_mismatch": first_bad, "n_comp_rows_mismatch": n_comp_rows_bad, "evaluator_s": round(time.time() - t_ev, 1),
            "AP": pix["AP"], "frames": [{k: rc[k] for k in ("image_id", "n_windows", "n_windows_full", "lat_ms",
                                                            "record_cpu_ms", "score_roi", "ap_image")} for rc in recs],
            "at_t_star": {k: v for k, v in segment_metrics_at(merged, t_star_index).items()
                          if k in ("fp_per_frame", "f1_mean", "tp_50", "fn_50", "fp_50", "sIoU_gt")},
            "merge_equals_evaluator": n_bad_t == 0}
        all_ok &= zres["merge_equals_evaluator"]
        # (b) z = 1 at t*: exact reproduction of the D0 run rows
        if z == 1.0:
            d0 = json.loads((WS / D0_JSON).read_text(encoding="utf-8"))
            d0_comp = sorted((c["image_id"], c["comp_idx"], c["area_px"], c["sIoU"]) for c in d0["per_component"]
                             if c["image_id"] in ids)
            my_comp = sorted((c["image_id"], c["comp_idx"], c["area_px"], c["sIoU"])
                             for c in component_rows_at(merged, t_star_index))
            d0_img = {r["image_id"]: r for r in d0["per_image"]}
            frames_t = {f.image_id: f for f in frames_at(merged, t_star_index)}
            img_bad = []
            for rc in merged:
                f, d = frames_t[rc["image_id"]], d0_img[rc["image_id"]]
                mine_i = {"fp_50": int(f.seg["fp_50"]), "tp_50": int(f.seg["tp_50"]),
                          "n_pred_comp": len(f.seg.sIoU_pred), "n_gt_comp": len(f.seg.sIoU_gt), "ap_image": rc["ap_image"],
                          "n_roi": rc["n_roi"], "n_pos": rc["n_pos"]}
                img_bad += [f"{rc['image_id']}:{k}" for k, v in mine_i.items() if v != d[k]]
            zres["d0_parity"] = {"n_components": len(my_comp), "components_equal": my_comp == d0_comp,
                                 "per_image_mismatch": img_bad, "ok": my_comp == d0_comp and not img_bad and bool(my_comp)}
            all_ok &= zres["d0_parity"]["ok"]
        res["zoom"][ztag(z)] = zres
        print(json.dumps({f"z{ztag(z)}": {k: v for k, v in zres.items() if k != "frames"}}), flush=True)
        del maps
    res["vram_peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    res["vram_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2 ** 30
    res["provenance_runner"] = runner.provenance
    res["all_ok"] = bool(all_ok)
    args.worker_out.parent.mkdir(parents=True, exist_ok=True)
    args.worker_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_ok": res["all_ok"], "vram_peak_alloc_gib": res["vram_peak_alloc_gib"]}), flush=True)
    return 0 if all_ok else 1


# --------------------------------------------------------------------------------------
# drivers (Forge upload in the parent process)
# --------------------------------------------------------------------------------------
def _spawn_worker(args: argparse.Namespace, out_json: Path) -> int:
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), args.cmd, "--manifest", str(args.manifest),
           "--worker-out", str(out_json)]
    if args.cmd == "shard":
        cmd += ["--z", str(args.z), "--num-shards", str(args.num_shards), "--shard", str(args.shard),
                "--tag", args.tag, "--out-dir", str(args.out_dir)] + (["--exhaustive"] if args.exhaustive else [])
    else:
        cmd += ["--image-ids", *args.image_ids, "--out-dir", str(args.out_dir),
                "--max-shard-hours", str(args.max_shard_hours)]
    print(f"[d1] worker -> {out_json}", flush=True)
    return subprocess.run(cmd, cwd=str(WS)).returncode


def drive(args: argparse.Namespace) -> int:
    from roadobs.frame_records import read_shard, sha256_file
    from roadobs.tracking import ForgeRun

    upload_cfg: dict[str, Any] = {}
    if args.upload_only is not None:
        out_json = ws_path(args.upload_only)
        upload_cfg = {"upload_only": True, "worker_json_sha256": sha256_file(out_json)}
        rc = 0
    else:
        name = (f"G2-D1-{args.tag}-shard{args.shard:02d}of{args.num_shards:02d}" if args.cmd == "shard"
                else args.task_id)
        out_json = WS / "results" / args.stage / f"{name}.json"
        rc = _spawn_worker(args, out_json)
        if not out_json.exists():
            raise SystemExit(rc or 1)
    data = json.loads(out_json.read_text(encoding="utf-8"))
    rc = rc or (0 if data["all_ok"] else 1)
    if args.mode == "disabled":
        return rc
    prov = provenance(args.manifest)

    if data["kind"] == "shard":
        shard = read_shard(WS / data["shard_path"])
        if sha256_file(WS / data["shard_path"]) != data["shard_sha256"]:
            raise RuntimeError("shard file changed since the worker wrote it")
        recs = shard["records"]
        metrics, nan_keys = summary_metrics(recs, shard["t_star_index"])
        metrics.update({"vram_peak_alloc_gib": shard["vram_peak_alloc_gib"],
                        "vram_peak_reserved_gib": shard["vram_peak_reserved_gib"], "thresh_p": shard["t_star"],
                        "thresh_p_is_fixed": 1.0, "zoom": shard["z"], "wall_s": shard["wall_s"]})
        task = f"G2-D1-{shard['tag']}-shard{shard['shard_index']:02d}of{shard['num_shards']:02d}"
        tags = ("diagnostic:D1", "d1:shard", f"zoom:{shard['z']:g}", f"mode:{shard['mode']}",
                *(("oracle:upper-bound",) if shard["z"] != 1.0 else ("baseline:z1",)))
        cfg = {"diagnostic": "D1", "kind": "zoom-shard", "tag": shard["tag"], "z": shard["z"], "mode": shard["mode"],
               "shard_index": shard["shard_index"], "num_shards": shard["num_shards"],
               "plan_sha256": shard["plan_sha256"], "shard_sha256": data["shard_sha256"],
               "shard_path": data["shard_path"], "worker_git_sha": shard["worker_git_sha"],
               "worker_git_dirty": shard["worker_git_dirty"], "worker_queue_job": shard["worker_queue_job"],
               "t_star": shard["t_star"], "t_star_source_sha256": shard["t_star_source_sha256"],
               "n_thresholds": len(shard["thresholds"]), "thresholds_lo_hi_step": [-12.0, 4.0, 0.25],
               "operating_point": "t* (D0 best pixel-F1); FP-matched t_eq per PREREG at merge/analysis",
               "window": list(WINDOW), "stride": list(STRIDE), **upload_cfg}
        with ForgeRun(stage=args.stage, task_id=task, agent=args.agent, split=json.loads(
                ws_path(args.manifest).read_text(encoding="utf-8"))["split"], prereg_id="G2", provenance=prov,
                config=cfg, mode=args.mode, tags=tags) as run:
            run.log_table("d1_curve", curve_rows(recs, shard["thresholds"]))
            run.finalize(n_evaluated=len(recs), n_manifest=len(shard["image_ids"]), metrics=metrics,
                         per_image=per_image_rows(recs), allow_nan_keys=nan_keys)
            print(f"[d1] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
        return rc

    # smoke
    metrics: dict[str, Any] = {"all_ok": float(data["all_ok"]), "worker_rc": rc, "n_thresholds": data["n_thresholds"]}
    for zt, zr in data.get("zoom", {}).items():
        metrics[f"z{zt}_merge_equals_evaluator"] = float(zr["merge_equals_evaluator"])
        metrics[f"z{zt}_n_thresholds_mismatch"] = zr["n_thresholds_mismatch"]
        metrics[f"z{zt}_AP"] = zr["AP"]
        metrics[f"z{zt}_record_cpu_ms_mean"] = sum(f["record_cpu_ms"] for f in zr["frames"]) / len(zr["frames"])
        metrics[f"z{zt}_lat_ms_mean"] = sum(f["lat_ms"] for f in zr["frames"]) / len(zr["frames"])
        for k, v in zr["at_t_star"].items():
            metrics[f"z{zt}_tstar_{k}"] = v
        if "d0_parity" in zr:
            metrics["d0_parity_ok"] = float(zr["d0_parity"]["ok"])
            metrics["d0_parity_n_components"] = zr["d0_parity"]["n_components"]
    for zt, p in data.get("plans", {}).items():
        metrics[f"plan_z{zt}_n_shards"] = p["n_shards"]
        metrics[f"plan_z{zt}_est_hours_total"] = p["est_hours_total"]
        metrics[f"plan_z{zt}_n_windows_total"] = p["n_windows_total"]
    for k in ("vram_peak_alloc_gib", "vram_peak_reserved_gib"):
        if k in data:
            metrics[k] = data[k]
    rows = [{"z": zt, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in f.items()}}
            for zt, zr in data.get("zoom", {}).items() for f in zr["frames"]]
    cfg = {"diagnostic": "D1", "kind": "records-merge-exactness-smoke", "image_ids": data["image_ids"],
           "zooms": data["zooms"], "t_star": data["t_star"], "worker_git_sha": data["worker_git_sha"],
           "worker_git_dirty": data["worker_git_dirty"], "worker_queue_job": data["worker_queue_job"],
           "max_shard_hours": args.max_shard_hours, **upload_cfg}
    with ForgeRun(stage=args.stage, task_id=args.task_id, agent=args.agent, split=json.loads(
            ws_path(args.manifest).read_text(encoding="utf-8"))["split"], prereg_id="G2", provenance=prov, config=cfg,
            mode=args.mode, tags=("diagnostic:D1", "smoke", f"all_ok:{data['all_ok']}")) as run:
        if rows:
            run.log_table("frames", rows)
        run.log_artifact_file(out_json, name=f"{args.task_id}-json", artifact_type="diagnostic")
        n = len(data["image_ids"])
        run.finalize(n_evaluated=n, n_manifest=n, metrics=metrics)
        print(f"[d1] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
    return rc


def cmd_merge(args: argparse.Namespace) -> int:
    from roadobs.frame_records import component_rows_at, merge_shards, read_shard, sha256_file
    from roadobs.tracking import ForgeRun

    d = ws_path(args.out_dir) / args.tag
    paths = sorted(d.glob("shard-*of*.json.gz"))
    shards = [read_shard(p) for p in paths]
    raw, items = load_items(args.manifest)
    if {s["manifest_sha256"] for s in shards} != {sha256_file(ws_path(args.manifest))}:
        raise AssertionError("shards were produced on a different manifest")
    recs = merge_shards(shards, [it["image_id"] for it in items])
    s0 = shards[0]
    metrics, nan_keys = summary_metrics(recs, s0["t_star_index"])
    metrics.update({"vram_peak_alloc_gib": max(s["vram_peak_alloc_gib"] for s in shards),
                    "vram_peak_reserved_gib": max(s["vram_peak_reserved_gib"] for s in shards),
                    "thresh_p": s0["t_star"], "thresh_p_is_fixed": 1.0, "zoom": s0["z"],
                    "gpu_hours": sum(s["wall_s"] for s in shards) / 3600})
    curve = curve_rows(recs, s0["thresholds"])
    out = {"tag": args.tag, "z": s0["z"], "mode": s0["mode"], "n_evaluated": len(recs), "n_manifest": len(items),
           "shards": [{"path": str(p.relative_to(WS)), "sha256": sha256_file(p)} for p in paths],
           "plan_sha256": s0["plan_sha256"], "worker_git_sha": s0["worker_git_sha"], "t_star": s0["t_star"],
           "metrics_at_t_star": metrics, "curve": curve}
    out_path = d / "merged.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("tag", "n_evaluated", "plan_sha256")}
                     | {k: metrics[k] for k in ("AP", "FPR95", "f1_mean", "fp_per_frame")}), flush=True)
    if args.mode == "disabled":
        return 0
    tags = ("diagnostic:D1", "d1:merged", f"zoom:{s0['z']:g}", f"mode:{s0['mode']}",
            *(("oracle:upper-bound",) if s0["z"] != 1.0 else ("baseline:z1",)))
    cfg = {"diagnostic": "D1", "kind": "zoom-merged", "tag": args.tag, "z": s0["z"], "mode": s0["mode"],
           "num_shards": len(shards), "plan_sha256": s0["plan_sha256"], "worker_git_sha": s0["worker_git_sha"],
           "shards": out["shards"], "t_star": s0["t_star"], "operating_point": "t* (D0 best pixel-F1)"}
    with ForgeRun(stage=args.stage, task_id=f"G2-D1-{args.tag}", agent=args.agent, split=raw["split"],
                  prereg_id="G2", provenance=provenance(args.manifest), config=cfg, mode=args.mode, tags=tags) as run:
        run.log_table("d1_curve", curve)
        run.log_artifact_file(out_path, name=f"G2-D1-{args.tag}-merged", artifact_type="diagnostic")
        run.finalize(n_evaluated=len(recs), n_manifest=len(items), metrics=metrics, per_image=per_image_rows(recs),
                     per_component=component_rows_at(recs, s0["t_star_index"]), allow_nan_keys=nan_keys)
        print(f"[d1] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    raw, _ = load_items(args.manifest)
    plan = make_plan(raw, args.z, args.num_shards, args.exhaustive)
    print(json.dumps({k: v for k, v in plan.items() if k != "shards"}
                     | {"shards": [{k: s[k] for k in ("shard_index", "n_frames", "n_windows", "est_hours")}
                                   | {"n_seq": len(s["seq_ids"])} for s in plan["shards"]]}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        p.add_argument("--out-dir", type=Path, default=Path("results/g2/d1"))
        p.add_argument("--agent", default="claude")
        p.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))

    p = sub.add_parser("plan")
    common(p)
    p.add_argument("--z", type=float, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--exhaustive", action="store_true")

    p = sub.add_parser("shard")
    common(p)
    p.add_argument("--z", type=float, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--exhaustive", action="store_true", help="every upstream window (default: exact ROI subset)")
    p.add_argument("--tag", default=None)
    p.add_argument("--stage", default="g2", choices=("debug", "g2"))
    p.add_argument("--worker-out", type=Path, default=None)
    p.add_argument("--upload-only", type=Path, default=None)

    p = sub.add_parser("merge")
    common(p)
    p.add_argument("--tag", required=True)
    p.add_argument("--stage", default="g2", choices=("debug", "g2"))

    p = sub.add_parser("smoke")
    common(p)
    p.set_defaults(out_dir=Path("results/debug"))
    p.add_argument("--image-ids", nargs="+", default=list(SMOKE_IDS))
    p.add_argument("--max-shard-hours", type=float, default=2.2)
    p.add_argument("--task-id", default="G2-D1-records-smoke")
    p.add_argument("--stage", default="debug", choices=("smoke", "debug"))
    p.add_argument("--worker-out", type=Path, default=None)
    p.add_argument("--upload-only", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "plan":
        return cmd_plan(args)
    if args.cmd == "merge":
        return cmd_merge(args)
    if args.cmd == "shard":
        if not 0 <= args.shard < args.num_shards:
            raise SystemExit("--shard must be in [0, --num-shards)")
        args.tag = args.tag or default_tag(args.z, args.exhaustive)
        if args.worker_out is not None:
            return shard_worker(args)
    if args.cmd == "smoke" and args.worker_out is not None:
        return smoke_worker(args)
    return drive(args)


if __name__ == "__main__":
    raise SystemExit(main())
