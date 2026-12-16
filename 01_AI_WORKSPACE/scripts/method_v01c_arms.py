#!/usr/bin/env python3
"""METHOD VoI / step V-01c-2b-2: GPU driver of the 11 arms on DEV-synth v1 (AMD-METHOD-V-01c-2b-2).

Per frame (one queue job per shard, 4 contiguous shards of the 484 manifest frames, fold = the frame's city):

1. coarse ``z_low`` pass (``method_v01b_capture.coarse_pass``: llr + road prediction in one replay, unchanged);
2. ``arms.coarse_context`` -> ``arms.select_arms`` (all 11 arms of ``value_maps.ARMS``, ``oracle_K41`` = diagnostic
   with the GT) -> ``arms.group_arms`` -> ``fusion.arm_maps`` per group (shared fine forwards, bit-identical to the
   per-arm passes);
3. per arm ``frame_records.make_record(g, label, g_maps.cal_grid())`` (49 thresholds, ``exact_ap=False``, as H-g2)
   + ``arms.selection_record`` (windows, cost, CPU times, overlap, small-component diagnostic). No map on disk.

R1 (GPU, first ``N_R1`` frames of each shard; the job exits != 0 if one fails):
  (a) the fine pass over all 276 candidates, read back = ``zoom_oracle.zoom_score(z = 2)`` (``torch.equal``);
  (b) every arm recomputed alone = the same arm from the grouped pass (``np.array_equal`` on ``g`` and ``fine``);
  (c) the coarse llr = ``zoom_oracle.zoom_score(z_low)`` (``torch.equal``);
  (d) the ``z = 1`` arm (``method_g_f1.frame_record``, sha-pinned producer) = the sha-pinned H-g2 record of the frame
      (all three calibrated records and the raw record, timing keys excluded): the gate "parity of the ``z = 1`` arm
      with the pinned records" of AMD-METHOD-V-01a.

Blind (R3): the Forge summary carries integrity, cost, geometry and latency only; no AP / F1 / FPR / recall of any arm
is computed or logged until the H-v1 rule (V-01c-3) is committed. The records go to the gzip shard on disk.
Latency here = the shared pass (diagnostic); the deployed-arm ABAB latency is a separate step (V-01c-2b-3).

Subcommands: ``shard`` (GPU, only via ``scripts/gpu_queue_runner.py``; spawns ``worker``, then uploads to Forge,
stage ``debug`` with explicit clean-tree guards), ``self-test`` (CPU, fusion stand-in model, no checkpoint, reads only
the pinned fit JSON and one pinned H-g2 shard header/records of DEV-synth), ``plan`` (CPU).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

import numpy as np  # noqa: E402

import method_v01b_capture as V01B  # noqa: E402
from roadobs.method import arms as AR  # noqa: E402
from roadobs.method import fusion as FU  # noqa: E402
from roadobs.method import g_maps as GM  # noqa: E402
from roadobs.method import windows as W  # noqa: E402

STEP: Final[str] = "V-01c-2b-2"
TAG: Final[str] = "devsynth-arms"
OUT_DIR: Final[Path] = Path("results/method/v01c")
MANIFEST: Final[Path] = V01B.MANIFEST
MANIFEST_SHA256: Final[str] = V01B.MANIFEST_SHA256
NUM_SHARDS: Final[int] = 4
N_R1: Final[int] = 2
CITIES: Final[tuple[str, ...]] = ("frankfurt", "lindau", "munster")
SEC_PER_FRAME_EST: Final[float] = 100.0        # ~125 shared forwards x 0.515 s + 11 records x ~2.3 s + selection
R1_SEC_PER_FRAME_EST: Final[float] = 560.0     # (a) 2 x 276 + (b) ~400 + (c) 4 + (d) 45 forwards
# z = 1 arm parity (R1 d): the H-g2 producer and its two shards, sha-pinned (method_g2_analyze pins the same values)
HG2_PRODUCER: Final[Path] = Path("scripts/method_g_f1.py")
HG2_PRODUCER_SHA256: Final[str] = "fa8064a92536bbcac446ec06a47dd04fb5987f602b45dfdbcb3b9b5d98bc0e65"
HG2_SHARD_SHA256: Final[dict[int, str]] = {
    0: "2d5ce29e2ebf25c056d9f515fe997c16aca38ec9a4a5a74b29f143f64f28d9e4",
    1: "19847890aa27fa9d635ccc8bd416f69e375686215ccef783f46069822517fa67"}
TIMING_KEYS: Final[frozenset[str]] = frozenset({"record_cpu_ms", "lat_ms"})
# R3: no outcome statistic in the Forge summary (checked in the self-test on the summary keys)
BLIND_FORBIDDEN: Final[tuple[str, ...]] = ("ap", "auprc", "f1", "fpr", "recall", "prec", "tp", "fp", "fn", "siou",
                                           "ppv", "n_gt_small_fine", "n_gt_comp_fine")
CODE_FILES: Final[tuple[str, ...]] = ("scripts/method_v01c_arms.py", "scripts/method_v01b_capture.py",
                                      "src/roadobs/method/arms.py", "src/roadobs/method/fusion.py",
                                      "src/roadobs/method/value_maps.py", "src/roadobs/method/windows.py",
                                      "src/roadobs/method/tau.py", "src/roadobs/method/zoom_oracle.py",
                                      "src/roadobs/method/g_maps.py", "src/roadobs/frame_records.py")


def ws_path(p: Path) -> Path:
    return p if p.is_absolute() else WS / p


def sha256_file(p: Path) -> str:
    return V01B.sha256_file(p)


# --------------------------------------------------------------------------------------------------- plan
def plan_from_items(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """All manifest frames in manifest order, ``NUM_SHARDS`` contiguous near-equal shards."""
    ids = [it["image_id"] for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate image ids in the manifest")
    bounds = [round(k * len(ids) / NUM_SHARDS) for k in range(NUM_SHARDS + 1)]
    shards = [ids[bounds[k]:bounds[k + 1]] for k in range(NUM_SHARDS)]
    core = {"tag": TAG, "num_shards": NUM_SHARDS, "shards": shards}
    sha = hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()
    return {**core, "plan_sha256": sha, "n_frames": len(ids)}


def require_clean(dirty: Any, where: str) -> None:
    """INC-001 / AMD-METHOD-V-01b-02: no data run and no upload from a dirty (or unknown) tree."""
    if dirty is not False:
        raise RuntimeError(f"refusing: {where} git tree dirty or unknown ({dirty!r})")


# --------------------------------------------------------------------------------------------------- per frame
def _nosync() -> None:
    return None


def frame_arms(runner: Any, x_z: Any, s_c: Any, road_c: np.ndarray, lbl: np.ndarray, params: FU.MethodParams,
               grid: Sequence[float], *, image_id: str, seq_id: str, sync: Callable[[], None] = _nosync
               ) -> tuple[dict[str, Any], dict[str, FU.ArmMap], AR.CoarseContext, dict[str, list[tuple[int, ...]]]]:
    """Selection + grouped fusion + per-arm records of one frame (all 11 arms; the oracle uses ``lbl == 1``)."""
    from roadobs.frame_records import make_record

    t0 = time.perf_counter()
    ctx = AR.coarse_context(s_c, road_c, params)
    gt = np.asarray(lbl) == 1
    sel = AR.select_arms(ctx, params, AR.ARM_ORDER, gt)
    arm_rects = {a: s["rects"] for a, s in sel.items()}
    groups = AR.group_arms(arm_rects)
    t1 = time.perf_counter()
    maps: dict[str, FU.ArmMap] = {}
    n_fwd = 0
    sync()
    t2 = time.perf_counter()
    for g in groups:
        out, nf = FU.arm_maps(runner, x_z, ctx.g_c, {a: arm_rects[a] for a in g}, params)
        maps.update(out)
        n_fwd += nf
    sync()
    t3 = time.perf_counter()
    union = {tuple(r) for rs in arm_rects.values() for r in rs}
    group_union = sum(len({tuple(r) for a in g for r in arm_rects[a]}) for g in groups)
    if n_fwd != group_union:
        raise RuntimeError(f"{image_id}: {n_fwd} shared forwards != {group_union} distinct windows per group")
    srec = AR.selection_record(sel, ctx, gt)
    records: dict[str, Any] = {}
    for a in AR.ARM_ORDER:
        m = maps[a]
        if m.cost != sel[a]["cost"] or m.n_fine_windows != len(arm_rects[a]):
            raise RuntimeError(f"{image_id}/{a}: fused cost {m.cost} != selected cost {sel[a]['cost']}")
        if not np.isfinite(m.g).all():
            raise FloatingPointError(f"{image_id}/{a}: non-finite fused map")
        records[a] = make_record(m.g, lbl, grid, image_id=image_id, seq_id=seq_id, exact_ap=False)
    gt_keys = {(r["n_roi"], r["n_pos"], tuple(r["size_gt"])) for r in records.values()}
    if len(gt_keys) != 1:
        raise AssertionError(f"{image_id}: arms disagree on the ROI / GT of the frame")
    t4 = time.perf_counter()
    rec = {"image_id": image_id, "seq_id": seq_id, "fold": params.fold, "selection": srec, "arms": records,
           "groups": groups, "n_forward_shared": int(n_fwd), "n_windows_union": len(union),
           "cpu_select_ms": round((t1 - t0) * 1e3, 1), "lat_fine_shared_ms": round((t3 - t2) * 1e3, 1),
           "cpu_record_ms": round((t4 - t3) * 1e3, 1)}
    return rec, maps, ctx, arm_rects


# --------------------------------------------------------------------------------------------------- R1 checks
def r1_candidates(runner: Any, img: np.ndarray, x_z: Any) -> dict[str, Any]:
    """(a) fine pass over all 276 candidates, read back == ``zoom_score(z = 2)``."""
    import torch

    from roadobs.method.zoom_oracle import zoom_score

    cand = W.candidate_windows(W.Z_FINE, img.shape[0], img.shape[1])
    fz = FU.fine_pass(runner, x_z, cand)
    if fz is None:
        raise RuntimeError("no candidate window")
    fn = FU.readback(fz, img.shape[:2])
    ref = zoom_score(runner, img, W.Z_FINE).llr
    ok = bool(torch.equal(fn.s2, ref)) and bool(fn.fine.all())
    return {"equal": ok, "max_abs": float((fn.s2 - ref).abs().nan_to_num(float("inf")).max()),
            "n_windows": fz.n_windows}


def maps_equal(a: FU.ArmMap, b: FU.ArmMap) -> bool:
    return bool(np.array_equal(a.g, b.g) and np.array_equal(a.fine, b.fine) and a.cost == b.cost)


def r1_alone(runner: Any, x_z: Any, g_c: np.ndarray, arm_rects: Mapping[str, Sequence[Sequence[int]]],
             params: FU.MethodParams, maps: Mapping[str, FU.ArmMap]) -> dict[str, Any]:
    """(b) each arm recomputed alone == the same arm of the grouped pass."""
    bad = []
    for a, rs in arm_rects.items():
        alone, _ = FU.arm_maps(runner, x_z, g_c, {a: rs}, params)
        if not maps_equal(alone[a], maps[a]):
            bad.append(a)
    return {"equal": not bad and len(arm_rects) > 0, "n_arms": len(arm_rects), "arms_mismatch": bad}


def r1_coarse(runner: Any, img: np.ndarray, llr_c: Any) -> dict[str, Any]:
    """(c) coarse llr of the driver == ``zoom_score(z_low)``."""
    import torch

    from roadobs.method.zoom_oracle import zoom_score

    ref = zoom_score(runner, img, W.Z_LOW).llr
    return {"equal": bool(torch.equal(ref, llr_c)), "max_abs": float((ref - llr_c).abs().max())}


def strip_timing(d: Any) -> Any:
    if isinstance(d, dict):
        return {k: strip_timing(v) for k, v in d.items() if k not in TIMING_KEYS}
    if isinstance(d, list):
        return [strip_timing(v) for v in d]
    return d


def same_json(a: Any, b: Any) -> bool:
    """Exact JSON equality, NaN == NaN (H-g1 R1 false positive, iter #22), timing keys excluded."""
    return (json.dumps(strip_timing(a), sort_keys=True, allow_nan=True)
            == json.dumps(strip_timing(b), sort_keys=True, allow_nan=True))


def z1_compare(new: Mapping[str, Any], pinned: Mapping[str, Any]) -> dict[str, Any]:
    """(d) the recomputed ``z = 1`` frame record (raw + 3 calibrated arms) == the pinned H-g2 record."""
    keys = [k for k in ("raw", "arms", "v_h", "v_h_source", "city", "seq_id", "image_id")
            if not same_json(new.get(k), pinned.get(k))]
    return {"equal": not keys, "mismatch": keys}


def load_hg2_pinned(ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Pinned H-g2 records of ``ids`` (shard sha + producer sha checked)."""
    import method_g_f1 as MF
    from roadobs.frame_records import read_shard

    if sha256_file(WS / HG2_PRODUCER) != HG2_PRODUCER_SHA256:
        raise RuntimeError("H-g2 producer changed since its shards were written")
    want, out = set(ids), {}
    for k, sha in HG2_SHARD_SHA256.items():
        p, _ = MF.shard_paths(k)
        if sha256_file(p) != sha:
            raise RuntimeError(f"{p}: sha256 != pin")
        sh = read_shard(p)
        if sh["manifest_sha256"] != MANIFEST_SHA256:
            raise RuntimeError(f"{p}: manifest differs")
        out.update({r["image_id"]: r for r in sh["records"] if r["image_id"] in want})
    if set(out) != want:
        raise RuntimeError(f"H-g2 records missing for {sorted(want - set(out))}")
    return out


# --------------------------------------------------------------------------------------------------- GPU worker
def out_paths(k: int) -> tuple[Path, Path]:
    d = ws_path(OUT_DIR) / TAG
    sfx = f"{k:02d}of{NUM_SHARDS:02d}"
    return d / f"shard-{sfx}.json.gz", d / f"worker-{sfx}.json"


def worker(args: argparse.Namespace) -> int:
    import g2_d1_oracle_resolution as D1

    D1._worker_env()
    import torch

    import method_g_f1 as MF
    from eval_uem_dd import load_label
    from roadobs.frame_records import write_shard
    from roadobs.inference.uem_dd import read_image_rgb
    from roadobs.tracking import git_state

    git_sha, git_dirty = git_state(WS)
    require_clean(git_dirty, "worker")
    raw, items = V01B.load_manifest()
    plan = plan_from_items(items)
    ids = plan["shards"][args.shard]
    by_id = {it["image_id"]: it for it in items}
    params = {c: FU.load_params(c) for c in CITIES}
    grid = GM.cal_grid()
    thetas, tprov = MF.load_thetas()
    finfo, fprov = MF.load_frame_info()
    t_star, t_src = D1.load_t_star()
    pinned = load_hg2_pinned(ids[:N_R1])
    remap = raw.get("label_remap", {})
    runner = D1._load_runner()
    torch.cuda.reset_peak_memory_stats()
    sync = torch.cuda.synchronize
    frames: list[dict[str, Any]] = []
    r1: dict[str, list[dict[str, Any]]] = {"a": [], "b": [], "c": [], "d": []}
    t_run = time.time()
    for n, iid in enumerate(ids, 1):
        it = by_id[iid]
        ip, lp = WS / it["image"], WS / it["label"]
        if sha256_file(ip) != it["sha256"] or sha256_file(lp) != it["label_sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {iid}")
        img = read_image_rgb(ip)
        lbl = load_label(lp, remap)
        p = params[it["city"]]
        sync()
        t0 = time.perf_counter()
        llr_c, road_c, n_c = V01B.coarse_pass(runner, img)
        sync()
        t1 = time.perf_counter()
        x_z = FU.zoomed_input(runner, img)
        rec, maps, ctx, arm_rects = frame_arms(runner, x_z, llr_c, road_c, lbl, p, grid, image_id=iid,
                                               seq_id=it["seq_id"], sync=sync)
        rec.update({"city": it["city"], "n_win_coarse": n_c, "lat_coarse_ms": round((t1 - t0) * 1e3, 1)})
        if n <= N_R1:
            r1["a"].append({"image_id": iid, **r1_candidates(runner, img, x_z)})
            r1["b"].append({"image_id": iid, **r1_alone(runner, x_z, ctx.g_c, arm_rects, p, maps)})
            r1["c"].append({"image_id": iid, **r1_coarse(runner, img, llr_c)})
            z1 = MF.frame_record(lambda it_: D1._score_frame(runner, it_, remap, 1.0, True, [t_star]), it,
                                 finfo[iid], thetas, grid)
            r1["d"].append({"image_id": iid, **z1_compare(z1, pinned[iid])})
            print(f"[v01c shard {args.shard}] R1 {iid}: " + " ".join(f"{k}={r1[k][-1]['equal']}" for k in r1),
                  flush=True)
            if not all(r1[k][-1]["equal"] for k in r1):          # fail fast: no GPU hours on a broken invariant
                args.worker_out.parent.mkdir(parents=True, exist_ok=True)
                args.worker_out.write_text(json.dumps({"kind": "v01c-arms-shard", "aborted_after": n, "R1": r1,
                                                       "all_ok": False, "worker_git_sha": git_sha}, indent=1,
                                                      default=str) + "\n", encoding="utf-8")
                print(json.dumps({"aborted": "R1 failed", "R1": r1}, default=str), flush=True)
                return 2
        del maps, x_z, llr_c
        frames.append(rec)
        print(f"[v01c shard {args.shard}] {n}/{len(ids)} {iid} fold={p.fold} fwd={rec['n_forward_shared']} "
              f"groups={len(rec['groups'])} fine={rec['lat_fine_shared_ms'] / 1e3:.1f}s "
              f"sel={rec['cpu_select_ms'] / 1e3:.1f}s rec={rec['cpu_record_ms'] / 1e3:.1f}s "
              f"elapsed={(time.time() - t_run) / 60:.1f}min", flush=True)
    r1_ok = {k: bool(v) and all(x["equal"] for x in v) for k, v in r1.items()}
    all_ok = bool(len(frames) == len(ids) and all(r1_ok.values()))
    shard_path, _ = out_paths(args.shard)
    header = {"step": STEP, "tag": TAG, "plan_sha256": plan["plan_sha256"], "manifest_sha256": MANIFEST_SHA256,
              "shard_index": args.shard, "num_shards": NUM_SHARDS, "image_ids": ids, "arms": list(AR.ARM_ORDER),
              "deployable": list(AR.DEPLOYABLE), "cal_thresholds": grid, "acc_budget_bytes": AR.ACC_BUDGET_BYTES,
              "params": {c: asdict(v) for c, v in params.items()}, "fit_json_sha256": FU.FIT_JSON_SHA256,
              "R1": r1, "R1_ok": r1_ok, "all_ok": all_ok, "t_star": t_star, **t_src, **tprov,
              "code_sha256": {f: sha256_file(WS / f) for f in CODE_FILES},
              "worker_git_sha": git_sha, "worker_git_dirty": git_dirty,
              "worker_queue_job": os.environ.get("ROADOBS_JOB_ID"),
              "vram_peak_alloc_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
              "vram_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30,
              "wall_s": round(time.time() - t_run, 1), "provenance_runner": runner.provenance,
              "h_tau1c_prov": {k: v for k, v in fprov.items() if isinstance(v, (str, int, float, bool))}}
    sha = write_shard(shard_path, header, frames)
    out = {"kind": "v01c-arms-shard", "shard_path": str(shard_path.relative_to(WS)), "shard_sha256": sha,
           "shard_index": args.shard, "n_frames": len(frames), "R1_ok": r1_ok, "all_ok": all_ok,
           "worker_git_sha": git_sha, "worker_git_dirty": git_dirty, "wall_s": header["wall_s"]}
    args.worker_out.parent.mkdir(parents=True, exist_ok=True)
    args.worker_out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out), flush=True)
    return 0 if all_ok else 1


# --------------------------------------------------------------------------------------------------- Forge (blind)
FORGE_STAGE: Final[str] = "debug"
FORGE_CFG_KEYS: Final[tuple[str, ...]] = ("step", "tag", "plan_sha256", "shard_index", "num_shards", "arms",
                                          "fit_json_sha256", "acc_budget_bytes", "worker_git_sha", "worker_git_dirty",
                                          "worker_queue_job", "code_sha256", "R1_ok")
FORGE_CFG_RENAME: Final[dict[str, str]] = {"manifest_sha256": "worker_manifest_sha256"}


def forge_config(sh: Mapping[str, Any], shard_sha256: str) -> dict[str, Any]:
    cfg = {k: sh[k] for k in FORGE_CFG_KEYS}
    cfg.update({"worker_manifest_sha256": sh["manifest_sha256"], "shard_sha256": shard_sha256,
                "logged": "integrity, cost, geometry, latency only; no outcome statistic before H-v1 (R3)"})
    return cfg


def shard_metrics(sh: Mapping[str, Any]) -> dict[str, float]:
    fr = sh["records"]
    m: dict[str, float] = {"n_evaluated": float(len(fr)), "n_expected": float(len(sh["image_ids"])),
                           "all_ok": float(sh["all_ok"]), "wall_s": float(sh["wall_s"]),
                           "vram_peak_alloc_gib": float(sh["vram_peak_alloc_gib"]),
                           "vram_peak_reserved_gib": float(sh["vram_peak_reserved_gib"])}
    m.update({f"R1{k}_ok": float(v) for k, v in sh["R1_ok"].items()})
    ctxs = [f["selection"]["context"] for f in fr]
    m.update({"n_coarse_fit_fail": float(sum(not c["v_h_ok"] for c in ctxs)),
              "n_roi_fallback": float(sum(c["roi_src"] == "fallback" for c in ctxs)),
              "rows_clip_lo_mean": float(np.mean([c["n_rows_clip_lo"] for c in ctxs])),
              "rows_clip_hi_mean": float(np.mean([c["n_rows_clip_hi"] for c in ctxs])),
              "fwd_shared_mean": float(np.mean([f["n_forward_shared"] for f in fr])),
              "win_union_mean": float(np.mean([f["n_windows_union"] for f in fr])),
              "lat_coarse_p50_s": float(np.median([f["lat_coarse_ms"] for f in fr]) / 1e3),
              "lat_fine_shared_p50_s": float(np.median([f["lat_fine_shared_ms"] for f in fr]) / 1e3),
              "cpu_select_p50_s": float(np.median([f["cpu_select_ms"] for f in fr]) / 1e3),
              "cpu_record_p50_s": float(np.median([f["cpu_record_ms"] for f in fr]) / 1e3)})
    for a in sh["arms"]:
        arms = [f["selection"]["arms"][a] for f in fr]
        m[f"cost_mean_{a}"] = float(np.mean([x["cost"] for x in arms]))
        m[f"deploy_cpu_p50_ms_{a}"] = float(np.median([x["deploy_cpu_ms"] for x in arms]))
        ov = [x["overlap_mean_roi"] for x in arms if x["overlap_mean_roi"] is not None]
        m[f"overlap_roi_mean_{a}"] = float(np.mean(ov)) if ov else float("nan")
        ff = [x["fine_frac_roi"] for x in arms if x["fine_frac_roi"] is not None]
        m[f"fine_frac_roi_mean_{a}"] = float(np.mean(ff)) if ff else float("nan")
    return m


def blind_ok(keys: Sequence[str]) -> bool:
    """No summary key names an outcome statistic (R3)."""
    toks = [set(k.lower().replace("-", "_").split("_")) for k in keys]
    return not any(t & set(BLIND_FORBIDDEN) for t in toks) and not any(
        f in k.lower() for k in keys for f in ("n_gt_small_fine", "n_gt_comp_fine", "auprc", "fpr95"))


def per_image_rows(sh: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for f in sh["records"]:
        c = f["selection"]["context"]
        rows.append({"image_id": f["image_id"], "city": f["city"], "fold": f["fold"], "v_h": c["v_h"],
                     "v_h_ok": c["v_h_ok"], "roi_src": c["roi_src"], "n_rows_clip_lo": c["n_rows_clip_lo"],
                     "n_forward_shared": f["n_forward_shared"], "n_windows_union": f["n_windows_union"],
                     "n_groups": len(f["groups"]), "lat_coarse_ms": f["lat_coarse_ms"],
                     "lat_fine_shared_ms": f["lat_fine_shared_ms"], "cpu_select_ms": f["cpu_select_ms"],
                     "cpu_record_ms": f["cpu_record_ms"]})
    return rows


def forge_upload(sh: Mapping[str, Any], shard_file: Path, shard_sha256: str, prov: Any, *, task: str, agent: str,
                 mode: str, run_dir: Path | None = None) -> tuple[str | None, str | None]:
    from roadobs.tracking import ForgeRun

    require_clean(prov.git_dirty, "upload")
    require_clean(sh["worker_git_dirty"], "worker")
    if not (prov.manifest_sha256 == sh["manifest_sha256"] == MANIFEST_SHA256):
        raise RuntimeError(f"manifest sha mismatch: provenance {prov.manifest_sha256} worker {sh['manifest_sha256']}")
    metrics = shard_metrics(sh)
    if not blind_ok(list(metrics)):
        raise RuntimeError("outcome statistic in the blind summary")
    nan_keys = tuple(k for k, v in metrics.items() if isinstance(v, float) and math.isnan(v))
    with ForgeRun(stage=FORGE_STAGE, task_id=task, agent=agent, split="DEV-synth-v1", prereg_id="METHOD",
                  provenance=prov, config=forge_config(sh, shard_sha256), mode=mode, run_dir=run_dir,  # type: ignore[arg-type]
                  tags=("method:voi", f"step:{STEP}", "arms")) as run:
        run.log_artifact_file(shard_file, name=f"{task}-records", artifact_type="v01c-arm-records")
        run.finalize(n_evaluated=len(sh["records"]), n_manifest=len(sh["image_ids"]),
                     metrics={k: v for k, v in metrics.items() if k not in ("n_evaluated", "n_expected")},
                     per_image=per_image_rows(sh), allow_nan_keys=nan_keys)
        ids = (run.run_id, run.url)
    return ids


def check_shard(sh: Mapping[str, Any], ids: Sequence[str]) -> dict[str, Any]:
    recs = sh["records"]
    cov = [r["image_id"] for r in recs] == list(ids) == list(sh["image_ids"])
    hdr = (sh["manifest_sha256"] == MANIFEST_SHA256 and sh["cal_thresholds"] == GM.cal_grid()
           and sh["arms"] == list(AR.ARM_ORDER) and sh["fit_json_sha256"] == FU.FIT_JSON_SHA256)
    n_thr = len(GM.cal_grid())
    integ = all(set(r["arms"]) == set(AR.ARM_ORDER) and all(len(a["seg"]) == n_thr for a in r["arms"].values())
                and len({a["n_pos"] for a in r["arms"].values()}) == 1 for r in recs)
    return {"coverage_ok": cov, "header_ok": hdr, "integrity_ok": integ,
            "all_ok": bool(cov and hdr and integ and sh["all_ok"])}


def shard(args: argparse.Namespace) -> int:
    import g2_d1_oracle_resolution as D1
    from roadobs.frame_records import read_shard

    shard_path, wj = out_paths(args.shard)
    rc = 0
    if not args.upload_only:
        wj.unlink(missing_ok=True)
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--shard", str(args.shard),
               "--worker-out", str(wj)]
        rc = subprocess.run(cmd, cwd=str(WS)).returncode
        if not wj.exists():
            raise SystemExit(rc or 1)
    d = json.loads(wj.read_text(encoding="utf-8"))
    if "aborted_after" in d:
        print(json.dumps({"aborted_after": d["aborted_after"], "R1": d["R1"]}), flush=True)
        return rc or 2
    if sha256_file(WS / d["shard_path"]) != d["shard_sha256"]:
        raise RuntimeError("shard file changed since the worker wrote it")
    sh = read_shard(WS / d["shard_path"])
    _raw, items = V01B.load_manifest()
    chk = check_shard(sh, plan_from_items(items)["shards"][args.shard])
    print(json.dumps({"checks": chk, "R1_ok": sh["R1_ok"]}), flush=True)
    rc = rc or (0 if chk["all_ok"] else 1)
    if args.mode == "disabled":
        return rc
    task = f"METHOD-{STEP}-{TAG}-shard{args.shard:02d}of{NUM_SHARDS:02d}"
    run_id, url = forge_upload(sh, WS / d["shard_path"], d["shard_sha256"], D1.provenance(MANIFEST), task=task,
                               agent=args.agent, mode=args.mode)
    print(f"[{STEP}] Logged to Forge: run_id={run_id} url={url}", flush=True)
    return rc


# --------------------------------------------------------------------------------------------------- self-test
class _Flaky(FU._Stub):
    """Negative witness for R1 (b): a forward that is not deterministic (tiny drift per call)."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        import torch

        self._calls = 0
        inner = self.model.forward

        def fwd(x: Any, return_seg: bool = True, return_ood: bool = True) -> Any:
            self._calls += 1
            out = inner(x, return_seg, return_ood)
            out.ood_score = out.ood_score + torch.tensor(1e-3 * self._calls)
            return out

        self.model.forward = fwd  # type: ignore[method-assign]


def self_test() -> dict[str, Any]:
    import faulthandler

    import torch

    from roadobs.frame_records import read_shard, write_shard
    from roadobs.tracking import ContractError, Provenance

    faulthandler.dump_traceback_later(900, exit=False)
    torch.set_num_threads(4)
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    H, Wd = W.H_IMG, W.W_IMG

    # --- plan: 4 contiguous covering shards, deterministic ---
    items = [{"image_id": f"x{i:03d}"} for i in range(484)]
    p1, p2 = plan_from_items(items), plan_from_items(items)
    flat = [i for s in p1["shards"] for i in s]
    checks["plan_contiguous_cover"] = (p1["plan_sha256"] == p2["plan_sha256"] and flat == [it["image_id"] for it in items]
                                       and [len(s) for s in p1["shards"]] == [121, 121, 121, 121])
    try:
        plan_from_items(items + [{"image_id": "x000"}])
        checks["plan_refuses_dup"] = False
    except ValueError:
        checks["plan_refuses_dup"] = True
    checks["clean_guard"] = all(_raises(lambda d=d: require_clean(d, "t"), RuntimeError) for d in (True, None, "x")) \
        and not _raises(lambda: require_clean(False, "t"), RuntimeError)

    # --- per-frame pipeline at the real geometry on the fusion stand-in (all 11 arms, fold params) ---
    params = FU.load_params("munster")
    s_c, road, gt = AR._synthetic(0)
    lbl = np.full((H, Wd), 255, np.uint8)
    lbl[road | gt] = 0
    lbl[gt] = 1
    r = FU._Stub(window=W.WINDOW, stride=W.STRIDE)
    img = np.full((H, Wd, 3), 128, dtype=np.uint8)
    img[gt] = 250
    x_z = FU.zoomed_input(r, img)
    grid = GM.cal_grid()[::8]
    t0 = time.perf_counter()
    rec, maps, ctx, arm_rects = frame_arms(r, x_z, s_c, road, lbl, params, grid, image_id="syn", seq_id="s")
    info["frame_s"] = round(time.perf_counter() - t0, 1)
    info["n_forward_shared"] = rec["n_forward_shared"]
    info["n_windows_union"] = rec["n_windows_union"]
    info["groups"] = rec["groups"]
    sel_ref = AR.select_arms(AR.coarse_context(s_c, road, params), params, AR.ARM_ORDER, gt)
    checks["frame_all_arms"] = (list(rec["arms"]) == list(AR.ARM_ORDER) and len(rec["arms"]) == 11
                                and all(len(a["seg"]) == len(grid) for a in rec["arms"].values()))
    checks["frame_selection_eq_arms"] = all(rec["selection"]["arms"][a]["rects"] == [list(q) for q in sel_ref[a]["rects"]]
                                            for a in AR.ARM_ORDER)
    checks["frame_costs"] = all(maps[a].cost == sel_ref[a]["cost"] == rec["selection"]["arms"][a]["cost"]
                                for a in AR.ARM_ORDER) and maps["uniform_K41"].cost == 44
    n_alone = sum(len(v) for v in arm_rects.values())
    info["forwards_alone_sum"] = n_alone
    checks["frame_shared_forwards"] = ((len(rec["groups"]) > 1 or rec["n_forward_shared"] == rec["n_windows_union"])
                                       and rec["n_windows_union"] <= rec["n_forward_shared"] < n_alone)
    checks["frame_maps_finite_and_fused"] = all(np.isfinite(m.g).all() for m in maps.values()) and bool(
        np.array_equal(maps["voi_K18"].g[~maps["voi_K18"].fine], ctx.g_c[~maps["voi_K18"].fine]))
    checks["frame_gt_shared"] = len({a["n_pos"] for a in rec["arms"].values()}) == 1 and \
        rec["arms"]["sahi"]["n_pos"] == int(gt.sum())
    checks["frame_timing_fields"] = all(rec[k] >= 0 for k in ("cpu_select_ms", "lat_fine_shared_ms", "cpu_record_ms"))

    # --- R1 (b): alone == grouped on the deterministic stub; the flaky stub is caught ---
    sub = {a: arm_rects[a] for a in ("band", "voi_K18", "sahi", "uniform_K18")}
    rb = r1_alone(r, x_z, ctx.g_c, sub, params, maps)
    checks["r1b_alone_eq_grouped"] = rb["equal"] and rb["n_arms"] == 4
    fl = _Flaky(window=W.WINDOW, stride=W.STRIDE)
    m_fl, _ = FU.arm_maps(fl, x_z, ctx.g_c, {a: sub[a] for a in ("voi_K18", "sahi")}, params)
    rb_fl = r1_alone(fl, x_z, ctx.g_c, {a: sub[a] for a in ("voi_K18", "sahi")}, params, m_fl)
    checks["r1b_catches_nondeterminism"] = not rb_fl["equal"] and len(rb_fl["arms_mismatch"]) >= 1
    one_ulp = FU.ArmMap(g=np.nextafter(maps["sahi"].g, np.inf), fine=maps["sahi"].fine,
                        n_fine_windows=maps["sahi"].n_fine_windows, cost=maps["sahi"].cost)
    checks["maps_equal_catches_1ulp"] = maps_equal(maps["sahi"], maps["sahi"]) and not maps_equal(maps["sahi"], one_ulp)
    del maps

    # --- R1 (a) and (c) on the stand-in at the real geometry (the real code paths of the GPU checks) ---
    t0 = time.perf_counter()
    ra = r1_candidates(r, img, x_z)
    info["r1a_s"] = round(time.perf_counter() - t0, 1)
    checks["r1a_candidates_eq_zoom_score"] = ra["equal"] and ra["n_windows"] == 276 and ra["max_abs"] == 0.0
    llr_c, road_c, n_c = V01B.coarse_pass(r, img)
    rc_ = r1_coarse(r, img, llr_c)
    checks["r1c_coarse_eq_zoom_score"] = rc_["equal"] and n_c == W.N_COARSE and road_c.shape == (H, Wd)
    rc_bad = r1_coarse(r, img, llr_c + 1e-6)
    checks["r1c_catches_drift"] = not rc_bad["equal"]
    del x_z

    # --- R1 (d) comparator on a pinned H-g2 record of DEV-synth (timing excluded, NaN == NaN, a change caught) ---
    import method_g_f1 as MF

    first = plan_from_items(V01B.load_manifest()[1])["shards"][0][:N_R1]
    pinned = load_hg2_pinned(first)
    pr = pinned[first[0]]
    rt = json.loads(json.dumps(pr, allow_nan=True))
    rt["raw"]["lat_ms"] = 1.0
    rt["arms"]["affine_z"]["record_cpu_ms"] = -1.0
    checks["r1d_equal_modulo_timing"] = z1_compare(rt, pr)["equal"] and set(pr["arms"]) == set(MF.ARMS)
    bad = json.loads(json.dumps(pr, allow_nan=True))
    bad["arms"]["affine_z"]["score_roi"][0] = float(np.nextafter(bad["arms"]["affine_z"]["score_roi"][0], np.inf))
    bad_raw = json.loads(json.dumps(pr, allow_nan=True))
    bad_raw["raw"]["n_pos"] += 1
    checks["r1d_catches_change"] = (z1_compare(bad, pr)["mismatch"] == ["arms"]
                                    and z1_compare(bad_raw, pr)["mismatch"] == ["raw"])
    checks["r1d_nan_eq_nan"] = same_json({"x": float("nan")}, {"x": float("nan")}) and not same_json({"x": 1.0}, {"x": 2.0})
    checks["r1d_pinned_cover_first_frames"] = sorted(pinned) == sorted(first) and \
        sha256_file(WS / HG2_PRODUCER) == HG2_PRODUCER_SHA256

    # --- shard round trip + checks + blind Forge upload end to end (ForgeRun disabled, no network) ---
    def _fake_rec(iid: str) -> dict[str, Any]:
        return {**rec, "image_id": iid, "city": "munster", "n_win_coarse": 4, "lat_coarse_ms": 1.0}

    ids = ["f0", "f1"]
    good = {"step": STEP, "tag": TAG, "plan_sha256": "p" * 64, "manifest_sha256": MANIFEST_SHA256, "shard_index": 0,
            "num_shards": NUM_SHARDS, "image_ids": ids, "arms": list(AR.ARM_ORDER), "deployable": list(AR.DEPLOYABLE),
            "cal_thresholds": GM.cal_grid(), "acc_budget_bytes": AR.ACC_BUDGET_BYTES, "fit_json_sha256": FU.FIT_JSON_SHA256,
            "R1": {}, "R1_ok": {"a": True, "b": True, "c": True, "d": True}, "all_ok": True,
            "code_sha256": {"x": "y"}, "worker_git_sha": "0" * 40, "worker_git_dirty": False, "worker_queue_job": "j",
            "vram_peak_alloc_gib": 5.0, "vram_peak_reserved_gib": 6.0, "wall_s": 1.0}
    prov = Provenance(git_sha="0" * 40, git_dirty=False, ckpt_sha256="c" * 64, manifest_sha256=MANIFEST_SHA256,
                      eval_sha="e" * 64, hashes_verified=True)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        sp = tdp / "shard.json.gz"
        sha = write_shard(sp, good, [_fake_rec(i) for i in ids])
        back = read_shard(sp)
        checks["shard_roundtrip"] = (sha == sha256_file(sp) and [x["image_id"] for x in back["records"]] == ids
                                     and back["records"][0]["selection"] == json.loads(json.dumps(rec["selection"])))
        # the real per-frame records carry 7 thresholds here: check_shard must flag them against the 49-grid
        c_bad = check_shard(back, ids)
        checks["check_shard_flags_grid"] = not c_bad["integrity_ok"] and c_bad["coverage_ok"] and c_bad["header_ok"]
        checks["check_shard_flags_coverage"] = not check_shard(back, ["f1", "f0"])["coverage_ok"]
        m = shard_metrics(back)
        info["summary_keys"] = len(m)
        checks["blind_summary"] = blind_ok(list(m)) and not blind_ok(["AP"]) and not blind_ok(["f1_mean"]) and \
            not blind_ok(["n_gt_small_fine_voi_K41"]) and not blind_ok(["FPR95"])

        def _upload(s: Mapping[str, Any], pv: Any) -> str:
            try:
                forge_upload(s, sp, sha, pv, task="selftest", agent="claude", mode="disabled", run_dir=tdp / "wb")
                return "ok"
            except ContractError as e:
                info.setdefault("contract_errors", []).append(str(e)[:200])
                return "contract"
            except RuntimeError:
                return "guard"

        cfg = forge_config(back, sha)
        checks["forge_upload_end_to_end"] = (_upload(back, prov) == "ok" and "manifest_sha256" not in cfg
                                             and cfg["worker_manifest_sha256"] == MANIFEST_SHA256)
        checks["forge_guards"] = (_upload({**back, "worker_git_dirty": True}, prov) == "guard"
                                  and _upload({**back, "manifest_sha256": "x" * 64}, prov) == "guard"
                                  and _upload(back, Provenance(**{**prov.as_config(), "git_dirty": True,
                                                                  "hash_problems": ()})) == "guard")
    faulthandler.cancel_dump_traceback_later()
    checks = {k: bool(v) for k, v in checks.items()}
    return {"ok": all(checks.values()), "n_pass": int(sum(checks.values())), "n_checks": len(checks),
            "checks": checks, "info": info}


def _raises(fn: Callable[[], Any], exc: type[BaseException]) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("shard")
    p.add_argument("--shard", type=int, required=True, choices=range(NUM_SHARDS))
    p.add_argument("--agent", default="claude")
    p.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    p.add_argument("--upload-only", action="store_true")
    p = sub.add_parser("worker")
    p.add_argument("--shard", type=int, required=True, choices=range(NUM_SHARDS))
    p.add_argument("--worker-out", type=Path, required=True)
    sub.add_parser("self-test")
    sub.add_parser("plan")
    args = ap.parse_args()
    if args.cmd == "self-test":
        res = self_test()
        print(json.dumps(res, indent=1, default=float))
        return 0 if res["ok"] else 1
    if args.cmd == "plan":
        _raw, items = V01B.load_manifest()
        pl = plan_from_items(items)
        cities = {it["image_id"]: it["city"] for it in items}
        print(json.dumps({"plan_sha256": pl["plan_sha256"], "n_frames": pl["n_frames"], "shards": [
            {"n": len(s), "est_hours": round((len(s) * SEC_PER_FRAME_EST + N_R1 * R1_SEC_PER_FRAME_EST) / 3600, 2),
             "cities": {c: sum(cities[i] == c for i in s) for c in CITIES}} for s in pl["shards"]]}, indent=1))
        return 0
    if args.cmd == "worker":
        return worker(args)
    return shard(args)


if __name__ == "__main__":
    raise SystemExit(main())
