#!/usr/bin/env python3
"""METHOD H-g2 (PREREG §D2a, F1 / recall branch): components of the tau-conditioned calibration vs the per-scale
calibration at z = 1 on DEV-synth v1, at equal false positives. Definition: ``coord/DECISIONS.md`` AMD-METHOD-G-02.

Subcommands
-----------
``shard``      GPU, only through ``scripts/gpu_queue_runner.py``. One shard of the pinned z = 1 exhaustive plan
               (``f1723fde``, 2 shards, the plan of the H-g1 row-hist runs). Per frame, the frozen UEM D-D llr
               (``g2_d1_oracle_resolution._score_frame``, unchanged) gives
               * ``raw``: ``make_record`` at ``[t*]`` only (regression R1' against the pinned row-hist z = 1 records);
               * ``arms[m]`` for ``m in ARMS``: ``g_maps.calibrated_map`` with the leave-one-city-out fold fit of
                 H-g1 for the frame's city (``primary.fold_fits[city][m]`` of the sha-pinned H-g1 JSON: fitted
                 WITHOUT that city), ``tau`` = H-tau1c predicted-road horizon (fallback 415.76), then
                 ``make_record`` on ``g_maps.cal_grid()`` (49 thresholds, ``exact_ap=False``).
               No score map is written. The worker writes one gzip-JSON shard + a worker JSON next to it; the parent
               uploads to Forge (stage ``exp``) the raw-``t*`` summary, R1' and integrity checks ONLY.
               **R3 (blind):** no statistic of a calibrated arm (components, F1, recall, FP) is computed or logged
               until the analysis code is committed with its self-test.
``self-test``  CPU, no model. ``g_maps`` self-test; pins; a fake-llr dry run on 3 real DEV-synth frames (one per
               city) through the real per-frame pipeline, shard writer / reader and the upload checks (Forge
               disabled); R1' comparator: NaN == NaN, a changed value / sIoU is caught; determinism; fold mapping.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

import numpy as np  # noqa: E402

import g2_d1_oracle_resolution as D1  # noqa: E402
import method_g_fit as MGF  # noqa: E402
from roadobs.method import g_calib as G  # noqa: E402
from roadobs.method import g_maps as GM  # noqa: E402

HYP = "H-g2"
TAG = "devsynth-z1-full"
OUT_DIR = Path("results/method/g2f1")
MANIFEST = Path("manifests/dev_synth_v1.json")
MANIFEST_SHA256 = MGF.MANIFEST_SHA256
Z, N_Z, ZID = 1.0, 2, 1                      # H-g1 scale index: 0 = z_low, 1 = z = 1
NUM_SHARDS = 2
PLAN_SHA256 = "f1723fde62d96b3cabeec2d49d8902cdb8ed46991d91cefa447b85452341a451"
H_G1_JSON = WS / "results/method/g/METHOD-H-g1-fit.json"
H_G1_JSON_SHA256 = "743ec426d0c1a72aa6c12f035be67ada4ad221bdaa81020868af5dc1c2f42331"
G_CALIB_SHA256 = "ae4a5054f7ec71659e54e0148c8604030998d1d861852d33022cd352b3d7696a"
REF, CAND = "affine_z", "tau5_z"
ARMS: tuple[str, ...] = (REF, CAND, "tau5")  # tau5 = the H-g1 candidate, informative only
RAW_PINNED = MGF.SCALES[1]["new"]            # row-hist z = 1 shards (sha-pinned), R1-exact vs the original D2a runs
R1P_KEYS = ("hw", "n_roi", "n_pos", "ap_image", "score_roi", "bc", "size_gt")


def ws_path(p: Path) -> Path:
    return p if p.is_absolute() else WS / p


def sha256_file(p: Path) -> str:
    return MGF.sha256_file(p)


# --------------------------------------------------------------------------------------------------- pins / inputs
def load_thetas() -> tuple[dict[str, dict[str, list[float]]], dict[str, Any]]:
    """``{city: {arm: theta}}`` = H-g1 leave-one-city-out fold fits (fit WITHOUT ``city``), all converged."""
    if sha256_file(H_G1_JSON) != H_G1_JSON_SHA256:
        raise SystemExit("H-g1 result JSON sha256 != pin")
    if sha256_file(WS / "src/roadobs/method/g_calib.py") != G_CALIB_SHA256:
        raise SystemExit("g_calib.py changed since H-g1")
    h1 = json.loads(H_G1_JSON.read_text())
    if h1["g_calib_sha256"] != G_CALIB_SHA256 or h1["git_dirty"] or h1["decision"]["g_method"] != REF:
        raise SystemExit("H-g1 JSON provenance / decision does not match")
    out: dict[str, dict[str, list[float]]] = {}
    for city, ff in h1["primary"]["fold_fits"].items():
        out[city] = {}
        for m in ARMS:
            f = ff[m]
            if not f["converged"] or f["names"] != G.param_names(m, N_Z):
                raise SystemExit(f"H-g1 fold {city}/{m}: not converged or unexpected parameters")
            out[city][m] = [float(x) for x in f["theta"]]
    return out, {"h_g1_json_sha256": H_G1_JSON_SHA256, "h_g1_git_sha": h1["git_sha"],
                 "h_g1_script_sha256": h1["script_sha256"], "g_calib_sha256": G_CALIB_SHA256,
                 "fold_cities": sorted(out)}


def load_frame_info() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Per frame: city, seq id, ``v_h`` (H-tau1c predicted-road horizon; label-free fallback if the fit failed)."""
    fr, _items, fprov = MGF.load_frames()             # manifest + H-tau1c sha pins, fallback pin
    vh = MGF.vh_for(fr, "pred", fprov["v_h_fallback_pred"], fprov["v_h_fallback_gt"])
    info = {iid: {"city": fr.cities[i], "seq_id": fr.seq_ids[i], "v_h": float(vh[i]),
                  "v_h_source": "pred" if bool(fr.pred_ok[i]) else "fallback"} for i, iid in enumerate(fr.image_ids)}
    return info, fprov


def load_raw_pinned(ids: Sequence[str] | None = None) -> tuple[dict[str, dict[str, Any]], int]:
    """Pinned raw z = 1 records (row-hist runs, R1-exact vs the original D2a runs) and their ``t*`` index."""
    recs: dict[str, dict[str, Any]] = {}
    t_idx: set[int] = set()
    for p, s in RAW_PINNED.items():
        hd = MGF.read_shard(WS / p, s)
        if hd["plan_sha256"] != PLAN_SHA256 or hd["manifest_sha256"] != MANIFEST_SHA256:
            raise SystemExit(f"{p}: plan / manifest differs from the pin")
        t_idx.add(int(hd["t_star_index"]))
        for r in hd["records"]:
            if ids is None or r["image_id"] in ids:
                recs[r["image_id"]] = r
    if len(t_idx) != 1:
        raise SystemExit("pinned raw shards disagree on t_star_index")
    return recs, t_idx.pop()


# --------------------------------------------------------------------------------------------------- per frame
def frame_record(score_fn: Callable[[dict[str, Any]], tuple[dict[str, Any], np.ndarray, np.ndarray]],
                 it: dict[str, Any], finfo: dict[str, Any], thetas: dict[str, dict[str, list[float]]],
                 grid: list[float]) -> dict[str, Any]:
    from roadobs.frame_records import make_record

    raw, llr, lbl = score_fn(it)
    if raw["image_id"] != it["image_id"] or llr.shape != tuple(raw["hw"]):
        raise AssertionError(f"{it['image_id']}: scorer returned another frame / shape")
    l = GM.l_rows(finfo["v_h"], llr.shape[0], Z)
    arms: dict[str, Any] = {}
    for m in ARMS:
        c = GM.calibrated_map(llr, m, thetas[finfo["city"]][m], l, ZID, N_Z)
        rec = make_record(c, lbl, grid, image_id=it["image_id"], seq_id=it["seq_id"], exact_ap=False)
        if rec["n_roi"] != raw["n_roi"] or rec["n_pos"] != raw["n_pos"] or rec["size_gt"] != raw["size_gt"]:
            raise AssertionError(f"{it['image_id']}/{m}: ROI / GT differs from the raw record")
        arms[m] = rec
    return {"image_id": it["image_id"], "seq_id": it["seq_id"], "city": finfo["city"], "v_h": finfo["v_h"],
            "v_h_source": finfo["v_h_source"], "raw": raw, "arms": arms}


def run_frames(score_fn: Callable[[dict[str, Any]], tuple[dict[str, Any], np.ndarray, np.ndarray]],
               items: Sequence[dict[str, Any]], finfo: dict[str, dict[str, Any]],
               thetas: dict[str, dict[str, list[float]]], log: Callable[[str], None] = lambda s: None
               ) -> list[dict[str, Any]]:
    grid = GM.cal_grid()
    out = []
    t0 = time.time()
    for n, it in enumerate(items, 1):
        if finfo[it["image_id"]]["seq_id"] != it["seq_id"]:
            raise AssertionError(f"{it['image_id']}: seq id differs between manifest and H-tau1c")
        r = frame_record(score_fn, it, finfo[it["image_id"]], thetas, grid)
        out.append(r)
        log(f"[{HYP}] {n}/{len(items)} {it['image_id']} lat={r['raw'].get('lat_ms', 0) / 1000:.1f}s "
            f"arms_cpu={sum(a['record_cpu_ms'] for a in r['arms'].values()) / 1000:.1f}s "
            f"elapsed={(time.time() - t0) / 60:.1f}min")
    return out


# --------------------------------------------------------------------------------------------------- checks
def _same(a: Any, b: Any) -> bool:
    """Exact JSON equality, NaN == NaN (the H-g1 R1 false positive, iter #22)."""
    return json.dumps(a, sort_keys=True, allow_nan=True) == json.dumps(b, sort_keys=True, allow_nan=True)


def r1p_compare(new: Sequence[dict[str, Any]], pinned: dict[str, dict[str, Any]], t_idx: int) -> dict[str, Any]:
    """R1': the raw record at ``t*`` of this run == the pinned record (all label / pixel keys, and its ``seg`` at the
    pinned ``t*`` index)."""
    bad: dict[str, list[str]] = {}
    for r in new:
        old = pinned.get(r["image_id"])
        if old is None:
            bad[r["image_id"]] = ["<missing>"]
            continue
        raw = r["raw"]
        ks = [k for k in R1P_KEYS if not _same(raw.get(k), old.get(k))]
        if len(raw["seg"]) != 1 or not _same(raw["seg"][0], old["seg"][t_idx]):
            ks.append("seg@t*")
        if ks:
            bad[r["image_id"]] = ks
    counts: dict[str, int] = {}
    for ks in bad.values():
        for k in ks:
            counts[k] = counts.get(k, 0) + 1
    return {"ok": not bad and len(new) > 0, "n_frames": len(new), "n_frames_mismatch": len(bad),
            "mismatch_keys": counts, "first_mismatch": sorted(bad)[:5]}


def integrity(recs: Sequence[dict[str, Any]], grid: list[float]) -> dict[str, Any]:
    """Structure-only checks of the calibrated records (no component statistic is read: R3)."""
    bad = []
    for r in recs:
        for m in ARMS:
            a = r["arms"].get(m)
            if a is None or len(a["seg"]) != len(grid) or a["bc"]["num_pos"] != r["raw"]["bc"]["num_pos"] or \
                    a["bc"]["num_neg"] != r["raw"]["bc"]["num_neg"] or not all(map(math.isfinite, a["score_roi"])):
                bad.append(f"{r['image_id']}/{m}")
    return {"ok": not bad and len(recs) > 0, "n_bad": len(bad), "first_bad": bad[:5]}


# --------------------------------------------------------------------------------------------------- GPU worker
def shard_paths(k: int) -> tuple[Path, Path]:
    d = ws_path(OUT_DIR) / TAG
    return d / f"shard-{k:02d}of{NUM_SHARDS:02d}.json.gz", d / f"worker-{k:02d}of{NUM_SHARDS:02d}.json"


def plan_ids(k: int) -> tuple[list[str], dict[str, Any], list[dict[str, Any]]]:
    raw, items = D1.load_items(MANIFEST)
    if sha256_file(ws_path(MANIFEST)) != MANIFEST_SHA256:
        raise SystemExit("manifest sha256 mismatch")
    plan = D1.make_plan(raw, Z, NUM_SHARDS, True)
    if plan["plan_sha256"] != PLAN_SHA256:
        raise SystemExit(f"plan {plan['plan_sha256']} != pinned {PLAN_SHA256}")
    return plan["shards"][k]["image_ids"], raw, items


def shard_worker(args: argparse.Namespace) -> int:
    D1._worker_env()
    import torch

    from roadobs.frame_records import write_shard
    from roadobs.tracking import git_state

    git_sha, git_dirty = git_state(WS)
    gst = GM.self_test()
    if not gst["ok"]:
        raise SystemExit(f"g_maps self-test failed: {gst['checks']}")
    ids, raw, items = plan_ids(args.shard)
    by_id = {it["image_id"]: it for it in items}
    thetas, tprov = load_thetas()
    finfo, fprov = load_frame_info()
    t_star, t_src = D1.load_t_star()
    runner = D1._load_runner()
    torch.cuda.reset_peak_memory_stats()
    remap = raw.get("label_remap", {})
    t0 = time.time()
    recs = run_frames(lambda it: D1._score_frame(runner, it, remap, Z, True, [t_star]), [by_id[i] for i in ids],
                      finfo, thetas, log=lambda s: print(s, flush=True))
    shard_path, _ = shard_paths(args.shard)
    worker_json = ws_path(args.worker_out)
    header = {"tag": TAG, "hyp": HYP, "z": Z, "mode": "exhaustive", "t_star": t_star, **t_src,
              "raw_thresholds": [t_star], "cal_thresholds": GM.cal_grid(), "arms": list(ARMS), "ref": REF,
              "cand": CAND, "zid": ZID, "manifest": str(MANIFEST), "manifest_sha256": MANIFEST_SHA256,
              "plan_sha256": PLAN_SHA256, "num_shards": NUM_SHARDS, "shard_index": args.shard, "image_ids": ids,
              **tprov, "h_tau1c": fprov, "thetas": thetas,
              "code_sha256": {p: sha256_file(WS / p) for p in ("scripts/method_g_f1.py", "src/roadobs/method/g_maps.py",
                                                               "scripts/g2_d1_oracle_resolution.py",
                                                               "src/roadobs/frame_records.py",
                                                               "scripts/method_g_fit.py", "src/roadobs/method/tau.py")},
              "worker_git_sha": git_sha, "worker_git_dirty": git_dirty,
              "worker_queue_job": os.environ.get("ROADOBS_JOB_ID"),
              "vram_peak_alloc_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
              "vram_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30,
              "wall_s": round(time.time() - t0, 1), "provenance_runner": runner.provenance}
    sha = write_shard(shard_path, header, recs)
    out = {"kind": "h-g2-shard", "shard_path": str(shard_path.relative_to(WS)), "shard_sha256": sha,
           "shard_index": args.shard, "n_frames": len(recs), "worker_git_sha": git_sha,
           "worker_git_dirty": git_dirty, "wall_s": header["wall_s"], "all_ok": True}
    worker_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out), flush=True)
    return 0


# --------------------------------------------------------------------------------------------------- upload
def check_shard(shard: dict[str, Any], ids: list[str], pinned: dict[str, dict[str, Any]], t_idx: int
                ) -> dict[str, Any]:
    recs = shard["records"]
    cov_ok = [r["image_id"] for r in recs] == ids == shard["image_ids"]
    r1p = r1p_compare(recs, pinned, t_idx)
    integ = integrity(recs, shard["cal_thresholds"])
    hdr_ok = (shard["plan_sha256"] == PLAN_SHA256 and shard["manifest_sha256"] == MANIFEST_SHA256 and
              shard["cal_thresholds"] == GM.cal_grid() and shard["arms"] == list(ARMS) and
              shard["h_g1_json_sha256"] == H_G1_JSON_SHA256)
    return {"coverage_ok": cov_ok, "header_ok": hdr_ok, "R1p": r1p, "integrity": integ,
            "all_ok": bool(cov_ok and hdr_ok and integ["ok"])}


def drive(args: argparse.Namespace) -> int:
    from roadobs.frame_records import read_shard
    from roadobs.tracking import ForgeRun

    shard_path, worker_json = shard_paths(args.shard)
    upload_cfg: dict[str, Any] = {}
    rc = 0
    if args.upload_only:
        upload_cfg = {"upload_only": True}
    else:
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "shard", "--shard", str(args.shard),
               "--worker-out", str(worker_json)]
        worker_json.unlink(missing_ok=True)
        rc = subprocess.run(cmd, cwd=str(WS)).returncode
        if not worker_json.exists():
            raise SystemExit(rc or 1)
    data = json.loads(worker_json.read_text(encoding="utf-8"))
    upload_cfg["worker_json_sha256"] = sha256_file(worker_json)
    if sha256_file(WS / data["shard_path"]) != data["shard_sha256"]:
        raise RuntimeError("shard file changed since the worker wrote it")
    shard = read_shard(WS / data["shard_path"])
    ids, _raw, _items = plan_ids(args.shard)
    pinned, t_idx = load_raw_pinned(set(ids))
    chk = check_shard(shard, ids, pinned, t_idx)
    print(json.dumps({"checks": chk}), flush=True)          # R1' + integrity before anything else
    rc = rc or (0 if (data["all_ok"] and chk["all_ok"]) else 1)
    if args.mode == "disabled":
        return rc
    raw_recs = [r["raw"] for r in shard["records"]]
    metrics, nan_keys = D1.summary_metrics(raw_recs, 0)     # raw llr at t* (not an H-g2 outcome)
    metrics.update({"vram_peak_alloc_gib": shard["vram_peak_alloc_gib"],
                    "vram_peak_reserved_gib": shard["vram_peak_reserved_gib"], "thresh_p": shard["t_star"],
                    "thresh_p_is_fixed": 1.0, "zoom": Z, "wall_s": shard["wall_s"],
                    "R1p_ok": float(chk["R1p"]["ok"]), "R1p_n_frames_mismatch": chk["R1p"]["n_frames_mismatch"],
                    "integrity_ok": float(chk["integrity"]["ok"]), "all_ok": float(chk["all_ok"]),
                    "n_fallback_vh": float(sum(r["v_h_source"] == "fallback" for r in shard["records"]))})
    for m in ARMS:
        metrics[f"cpu_ms_mean_{m}"] = float(np.mean([r["arms"][m]["record_cpu_ms"] for r in shard["records"]]))
    task = f"METHOD-{HYP}-{TAG}-shard{args.shard:02d}of{NUM_SHARDS:02d}"
    cfg = {"hypothesis": HYP, "kind": "calibrated-records-shard", "tag": TAG, "z": Z, "arms": list(ARMS),
           "ref": REF, "cand": CAND, "shard_index": args.shard, "num_shards": NUM_SHARDS,
           "plan_sha256": PLAN_SHA256, "shard_sha256": data["shard_sha256"], "shard_path": data["shard_path"],
           "worker_git_sha": shard["worker_git_sha"], "worker_git_dirty": shard["worker_git_dirty"],
           "worker_queue_job": shard["worker_queue_job"], "h_g1_json_sha256": H_G1_JSON_SHA256,
           "cal_grid_lo_hi_step": [GM.CAL_GRID_LO, GM.CAL_GRID_HI, GM.CAL_GRID_STEP],
           "summary_metrics": "raw UEM llr at t* (regression arm); calibrated arms blind until analysis (R3)",
           "code_sha256": shard["code_sha256"], **upload_cfg}
    per_image = [{"image_id": r["image_id"], "seq_id": r["seq_id"], "city": r["city"], "v_h": r["v_h"],
                  "v_h_source": r["v_h_source"], "lat_ms": r["raw"]["lat_ms"],
                  **{f"cpu_ms_{m}": r["arms"][m]["record_cpu_ms"] for m in ARMS}} for r in shard["records"]]
    with ForgeRun(stage="exp", task_id=task, agent=args.agent, split="DEV-synth-v1", prereg_id="METHOD",
                  provenance=D1.provenance(MANIFEST), config=cfg, mode=args.mode,
                  tags=("method:g", f"hyp:{HYP}", "h-g2:shard", "blind:R3", f"R1p:{chk['R1p']['ok']}")) as run:
        run.log_artifact_file(WS / data["shard_path"], name=f"{task}-records", artifact_type="h-g2-shard")
        run.finalize(n_evaluated=len(raw_recs), n_manifest=len(ids), metrics=metrics, per_image=per_image,
                     allow_nan_keys=nan_keys)
        print(f"[{HYP}] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
    return rc


# --------------------------------------------------------------------------------------------------- self-test
def _fake_scorer(t_star: float, remap: dict[str, int]) -> Callable[[dict[str, Any]], tuple[dict, np.ndarray, np.ndarray]]:
    """Deterministic fake llr on the REAL label: obstacles high, road low, smooth row trend + seeded noise."""
    from eval_uem_dd import load_label, sha256_file as sh
    from roadobs.frame_records import make_record

    def score(it: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        lp = WS / it["label"]
        if sh(lp) != it["label_sha256"]:
            raise RuntimeError("label sha mismatch")
        lbl = load_label(lp, remap)
        rng = np.random.default_rng(int.from_bytes(it["image_id"].encode()[-4:], "little"))
        h, w = lbl.shape
        trend = np.linspace(-4.0, 0.0, h, dtype=np.float32)[:, None]
        blobs = np.kron(rng.normal(0, 1.5, (h // 16, w // 16)), np.ones((16, 16)))   # smooth (realistic) noise
        llr = (-10.0 + trend + 11.0 * (lbl == 1) + blobs + rng.normal(0, 0.05, (h, w))).astype(np.float32)
        rec = make_record(llr, lbl, [t_star], image_id=it["image_id"], seq_id=it["seq_id"])
        rec.update({"z": Z, "hw_zoom": [h, w], "n_windows": 0, "n_windows_full": 0, "n_filled_native": 0,
                    "lat_ms": 0.0})
        return rec, llr, lbl

    return score


def cmd_self_test(_args: argparse.Namespace) -> int:
    from roadobs.frame_records import read_shard, write_shard

    t0 = time.time()
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    gst = GM.self_test()
    checks["g_maps_self_test"] = gst["ok"]
    thetas, tprov = load_thetas()
    finfo, fprov = load_frame_info()
    checks["fold_cities"] = tprov["fold_cities"] == ["frankfurt", "lindau", "munster"]
    checks["fold_thetas_differ"] = all(thetas["frankfurt"][m] != thetas["lindau"][m] != thetas["munster"][m]
                                       for m in ARMS)
    checks["frames_484"] = len(finfo) == MGF.N_FRAMES and sum(f["v_h_source"] == "fallback"
                                                               for f in finfo.values()) == 21
    t_star, _ = D1.load_t_star()
    ids0, raw, items = plan_ids(0)
    ids1, _, _ = plan_ids(1)
    checks["plan_pinned_267_217"] = (len(ids0), len(ids1)) == (267, 217)
    pinned, t_idx = load_raw_pinned()
    checks["pinned_raw_484"] = len(pinned) == MGF.N_FRAMES and t_idx == 65
    # one frame per city, the first one with a predicted-road horizon and one with the fallback if any
    by_id = {it["image_id"]: it for it in items}
    pick: list[str] = []
    for c in ("frankfurt", "lindau", "munster"):
        pick.append(next(i for i in [*ids0, *ids1] if finfo[i]["city"] == c and finfo[i]["v_h_source"] == "pred"))
    fb = next(i for i in [*ids0, *ids1] if finfo[i]["v_h_source"] == "fallback")
    pick.append(fb)
    score = _fake_scorer(t_star, raw.get("label_remap", {}))
    recs = run_frames(score, [by_id[i] for i in pick], finfo, thetas)
    grid = GM.cal_grid()
    info["arm_cpu_ms"] = {m: [r["arms"][m]["record_cpu_ms"] for r in recs] for m in ARMS}
    info["raw_cpu_ms"] = [r["raw"]["record_cpu_ms"] for r in recs]
    checks["arms_present"] = all(set(r["arms"]) == set(ARMS) and len(r["arms"][m]["seg"]) == len(grid)
                                 for r in recs for m in ARMS)
    checks["fold_theta_by_city"] = all(r["city"] == finfo[r["image_id"]]["city"] for r in recs)
    checks["fallback_frame_used"] = recs[-1]["v_h_source"] == "fallback" and \
        recs[-1]["v_h"] == fprov["v_h_fallback_pred"]
    # the map an arm was evaluated on is g(llr, tau) with its city's fold theta: rebuild one and compare records
    r0 = recs[0]
    _, llr0, lbl0 = score(by_id[r0["image_id"]])
    from roadobs.frame_records import make_record
    c0 = GM.calibrated_map(llr0, CAND, thetas[r0["city"]][CAND], GM.l_rows(r0["v_h"], llr0.shape[0], Z), ZID, N_Z)
    re = make_record(c0, lbl0, grid, image_id=r0["image_id"], seq_id=r0["seq_id"], exact_ap=False)
    checks["arm_record_reproducible"] = _same({k: v for k, v in re.items() if k != "record_cpu_ms"},
                                              {k: v for k, v in r0["arms"][CAND].items() if k != "record_cpu_ms"})
    other = next(c for c in thetas if c != r0["city"])
    c_wrong = GM.calibrated_map(llr0, CAND, thetas[other][CAND], GM.l_rows(r0["v_h"], llr0.shape[0], Z), ZID, N_Z)
    checks["other_fold_gives_other_map"] = not np.array_equal(c0, c_wrong)
    # determinism of the whole per-frame pipeline
    recs2 = run_frames(score, [by_id[pick[1]]], finfo, thetas)

    def strip(r: dict[str, Any]) -> Any:
        return {"raw": {k: v for k, v in r["raw"].items() if k != "record_cpu_ms"},
                "arms": {m: {k: v for k, v in a.items() if k != "record_cpu_ms"} for m, a in r["arms"].items()}}

    checks["deterministic"] = _same(strip(recs2[0]), strip(recs[1]))
    # shard round trip + upload checks (the fake raw records are their own pin)
    with tempfile.TemporaryDirectory(prefix="hg2_selftest_") as td:
        p = Path(td) / "shard.json.gz"
        hdr = {"tag": TAG, "hyp": HYP, "z": Z, "t_star": t_star, "raw_thresholds": [t_star], "cal_thresholds": grid,
               "arms": list(ARMS), "plan_sha256": PLAN_SHA256, "manifest_sha256": MANIFEST_SHA256,
               "h_g1_json_sha256": H_G1_JSON_SHA256, "image_ids": pick}
        write_shard(p, hdr, recs)
        sh = read_shard(p)
        fake_pin = {r["image_id"]: {**r["raw"], "seg": [{"x": 0}] * t_idx + [r["raw"]["seg"][0]]} for r in recs}
        chk = check_shard(sh, pick, fake_pin, t_idx)
        checks["roundtrip_checks_ok"] = chk["all_ok"] and chk["R1p"]["ok"]
        info["roundtrip"] = chk
    # R1' comparator: NaN == NaN passes; a changed value / sIoU / missing frame fails
    nan_pin = {k: {**v, "ap_image": math.nan} for k, v in fake_pin.items()}
    nan_new = [{**r, "raw": {**r["raw"], "ap_image": math.nan}} for r in recs]
    checks["r1p_nan_equal"] = r1p_compare(nan_new, nan_pin, t_idx)["ok"]
    bad_pin = json.loads(json.dumps(fake_pin, allow_nan=True))
    bad_pin[pick[0]]["n_pos"] += 1
    checks["r1p_catches_value"] = r1p_compare(recs, bad_pin, t_idx)["mismatch_keys"] == {"n_pos": 1}
    bad_pin = json.loads(json.dumps(fake_pin, allow_nan=True))
    seg = bad_pin[pick[1]]["seg"][t_idx]
    if seg["sIoU_gt"]:
        seg["sIoU_gt"][0] = seg["sIoU_gt"][0] + 1e-12
    else:
        seg["fp"][0] += 1
    checks["r1p_catches_seg"] = r1p_compare(recs, bad_pin, t_idx)["mismatch_keys"] == {"seg@t*": 1}
    checks["r1p_catches_missing"] = not r1p_compare(recs, {}, t_idx)["ok"]
    bad_recs = json.loads(json.dumps(recs, allow_nan=True))
    bad_recs[0]["arms"][CAND]["seg"].pop()
    checks["integrity_catches_short_seg"] = not integrity(bad_recs, grid)["ok"]
    checks = {k: bool(v) for k, v in checks.items()}
    ok = all(checks.values())
    print(json.dumps({"ok": ok, "n_checks": len(checks), "n_pass": sum(checks.values()), "checks": checks,
                      "info": {k: v for k, v in info.items() if k != "roundtrip"},
                      "est_cpu_s_per_frame_arms": float(np.mean([sum(v[i] for v in info["arm_cpu_ms"].values())
                                                                 for i in range(len(pick))]) / 1000),
                      "seconds": round(time.time() - t0, 1)}, indent=1, default=float))
    return 0 if ok else 1


# --------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("shard")
    s.add_argument("--shard", type=int, required=True)
    s.add_argument("--worker-out", type=Path, default=None, help="(internal) run the GPU worker, write this JSON")
    s.add_argument("--upload-only", action="store_true", help="re-upload an existing worker JSON (no model, no GPU)")
    s.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    s.add_argument("--agent", default="claude")
    sub.add_parser("self-test")
    args = ap.parse_args()
    if args.cmd == "self-test":
        return cmd_self_test(args)
    if not 0 <= args.shard < NUM_SHARDS:
        raise SystemExit(f"--shard must be in [0, {NUM_SHARDS})")
    if args.worker_out is not None:
        return shard_worker(args)
    return drive(args)


if __name__ == "__main__":
    raise SystemExit(main())
