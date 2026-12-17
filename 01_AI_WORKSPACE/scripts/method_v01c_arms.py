#!/usr/bin/env python3
"""METHOD VoI / step V-01c-3c: GPU driver of the 11 arms on DEV-real, the decisive H-v1 run (AMD-METHOD-V-01c-3c).

Same per-frame code as the pinned DEV-synth driver of V-01c-2b-2 (``git show 913b176:scripts/method_v01c_arms.py``,
sha ``2b7cf6f8…``, AMD-METHOD-V-01c-2b-2), with the changes fixed by AMD-METHOD-V-01c-3a / -3b:

* split = DEV-real ``manifests/laf_train_g2_stride5_229.json`` (229 frames, 4 contiguous shards in manifest order),
  parameters of the ``final`` fold of the pinned V-01b-fit (0 parameters fitted on DEV-real);
* records on ``grid_v01c.arm_grid()`` (101 thresholds, prefix = ``g_maps.cal_grid()``); the header keeps the key
  ``cal_thresholds`` (read by ``method_v01c_analyze.check_arm_shards``);
* R1 (d) = parity of the H-v1 baseline: ``g2_d1_oracle_resolution._score_frame`` (``z = 1``, roi-exact, the D1
  thresholds) recomputed = the sha-pinned D1 ``z1-roi`` record of the frame (every key, timing keys excluded);
* R1 (e) = BEFORE any DEV-real frame is read, the 2 R1 frames of the pinned DEV-synth shard ``k`` (8 frames over the 4
  shards) go through the same per-frame code on ``arm_grid()``; every arm record cut to its first 49 thresholds, plus
  the selection, groups and forward counts = the frame record of the pinned DEV-synth shard (exact JSON, NaN == NaN,
  timing keys excluded). The only code change since the audited DEV-synth run is this driver + ``grid_v01c.py``;
  the other producer files must have the sha recorded in the pinned DEV-synth header (checked before the GPU work).

Per frame: coarse ``z_low`` pass -> ``arms.coarse_context`` -> ``arms.select_arms`` (all 11 arms, ``oracle_K41`` =
diagnostic with the GT) -> ``arms.group_arms`` -> ``fusion.arm_maps`` per group -> per arm
``frame_records.make_record(g, label, arm_grid(), exact_ap=False)`` + ``arms.selection_record``. No map on disk.

R1 (a)-(d) on the first ``N_R1`` DEV-real frames of each shard: (a) fine pass over all 276 candidates = ``zoom_score(z =
2)``; (b) every arm alone = grouped; (c) coarse llr = ``zoom_score(z_low)``; (d) as above. Any failed R1 => exit 2, only
the worker JSON is written. Every attempt that does not end in a checked shard is logged to Forge as ``negative``
(R1 abort, worker crash, failed shard checks), so the single DEV-real arm run cannot be picked among attempts
(audit #38 obs. 1). ``shard`` accepts only ``--mode online`` / ``offline`` (no invisible ``disabled`` run).

Blind (R3): the Forge summary carries integrity, cost, geometry and latency only (``blind_ok``); the outcome statistics
come only from ``method_v01c_analyze.py run --split dev-real`` after the pin-only commit. Stage ``debug`` because the
eval stages require outcome keys; explicit clean-tree guards instead (worker, upload, negative runs).

Subcommands: ``shard`` (GPU, only via ``scripts/gpu_queue_runner.py``; spawns ``worker``, then uploads), ``self-test``
(CPU, fusion stand-in model, no checkpoint; reads the 4 pinned DEV-synth arm shards, the pinned D1 ``z1-roi`` baseline
records and the DEV-real manifest id list, no DEV-real frame), ``plan`` (CPU).
"""

from __future__ import annotations

import argparse
import copy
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
from roadobs.method import grid_v01c as GV  # noqa: E402
from roadobs.method import windows as W  # noqa: E402

STEP: Final[str] = "V-01c-3c"
TAG: Final[str] = "devreal-arms"                    # = method_v01c_analyze SPLITS['dev-real']['arms_dir'] leaf
SPLIT: Final[str] = "dev-real"
FORGE_SPLIT: Final[str] = "DEV-real"
OUT_DIR: Final[Path] = Path("results/method/v01c")
MANIFEST: Final[Path] = Path("manifests/laf_train_g2_stride5_229.json")
MANIFEST_SHA256: Final[str] = "09fddecb4638dc6f1234653a40947037ba8cc424e13e5a9c8a2c85b84012b905"
FOLD: Final[str] = "final"
NUM_SHARDS: Final[int] = 4
N_R1: Final[int] = 2
N_PREFIX: Final[int] = 49                           # len(g_maps.cal_grid()) = prefix of grid_v01c.arm_grid()
CITIES: Final[tuple[str, ...]] = ("frankfurt", "lindau", "munster")
SEC_PER_FRAME_EST: Final[float] = 120.0             # DEV-synth 87-105 s / frame (V-01c-2b-2) + 15 % (101 thresholds)
R1_SEC_PER_FRAME_EST: Final[float] = 560.0          # (a) 2 x 276 + (b) ~400 + (c) 4 + (d) ~45 forwards
LOAD_SEC_EST: Final[float] = 300.0
# R1 (d): the H-v1 baseline of DEV-real (method_v01c_analyze pins the same file, index and cap)
Z1ROI_PATH: Final[Path] = Path("results/g2/d1/z1-roi/shard-00of01.json.gz")
Z1ROI_SHA256: Final[str] = "206b13348aa68c989d63f51eb1bae94612bf81142bbfab69b65d9aaf32e02122"
Z1ROI_T_INDEX: Final[int] = 65
# R1 (e): the pinned DEV-synth arm shards of V-01c-2b-2 (= worker-*.json = method_v01c_analyze pins)
DS_ARMS_DIR: Final[Path] = Path("results/method/v01c/devsynth-arms")
DS_SHARD_SHA256: Final[dict[int, str]] = {
    0: "253708ee612b94a045d2c4ac50edb309193cef5643452871cc73e9a711e3c7e0",
    1: "150dd0fd98a92eb59d7afa96054959da1be3d9b2998f2cac6d2cb97b5fbe813f",
    2: "fe9ad722e505cda00553b07925288734e8cba05833d43032726e80773e847148",
    3: "6d17fa0b820aa70052b4ea4d7eb10783a73e26a43074c336789d4ca367137d6f"}
DS_DRIVER: Final[str] = "scripts/method_v01c_arms.py"
TIMING_KEYS_D: Final[frozenset[str]] = frozenset({"record_cpu_ms", "lat_ms"})
# every timing field of a V-01c frame record (perf_counter values); the self-test checks this is exactly the set of
# "ms" keys of a real pinned DEV-synth record, so no other key is ever excluded from R1 (e)
TIMING_KEYS_E: Final[frozenset[str]] = frozenset({
    "record_cpu_ms", "lat_coarse_ms", "cpu_select_ms", "lat_fine_shared_ms", "cpu_record_ms",
    "map_cpu_ms", "select_cpu_ms", "deploy_cpu_ms", "cpu_ms_calib", "cpu_ms_geom"})
# R3: no outcome statistic in the Forge summary (checked in the self-test on the summary keys)
BLIND_FORBIDDEN: Final[tuple[str, ...]] = ("ap", "auprc", "f1", "fpr", "recall", "prec", "tp", "fp", "fn", "siou",
                                           "ppv", "n_gt_small_fine", "n_gt_comp_fine")
CODE_FILES: Final[tuple[str, ...]] = ("scripts/method_v01c_arms.py", "scripts/method_v01b_capture.py",
                                      "src/roadobs/method/arms.py", "src/roadobs/method/fusion.py",
                                      "src/roadobs/method/value_maps.py", "src/roadobs/method/windows.py",
                                      "src/roadobs/method/tau.py", "src/roadobs/method/zoom_oracle.py",
                                      "src/roadobs/method/g_maps.py", "src/roadobs/frame_records.py",
                                      "src/roadobs/method/grid_v01c.py", "scripts/g2_d1_oracle_resolution.py")


def ws_path(p: Path) -> Path:
    return p if p.is_absolute() else WS / p


def sha256_file(p: Path) -> str:
    return V01B.sha256_file(p)


def load_manifest() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """DEV-real manifest (sha-pinned): ids, paths and sha256 only; no frame is read here."""
    p = ws_path(MANIFEST)
    if sha256_file(p) != MANIFEST_SHA256:
        raise SystemExit("DEV-real manifest sha256 != pin")
    raw = json.loads(p.read_text(encoding="utf-8"))
    return raw, raw["items"]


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


def load_frame(it: Mapping[str, Any], remap: Mapping[str, int]) -> tuple[np.ndarray, np.ndarray]:
    from eval_uem_dd import load_label
    from roadobs.inference.uem_dd import read_image_rgb

    ip, lp = WS / it["image"], WS / it["label"]
    if sha256_file(ip) != it["sha256"] or sha256_file(lp) != it["label_sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {it['image_id']}")
    return read_image_rgb(ip), load_label(lp, remap)


def frame_arms(runner: Any, x_z: Any, s_c: Any, road_c: np.ndarray, lbl: np.ndarray, params: FU.MethodParams,
               grid: Sequence[float], *, image_id: str, seq_id: str, sync: Callable[[], None] = _nosync
               ) -> tuple[dict[str, Any], dict[str, FU.ArmMap], AR.CoarseContext, dict[str, list[tuple[int, ...]]]]:
    """Selection + grouped fusion + per-arm records of one frame (all 11 arms; the oracle uses ``lbl == 1``).
    Unchanged from V-01c-2b-2 (R1 e checks it on the audited frames)."""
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


def process_frame(runner: Any, img: np.ndarray, lbl: np.ndarray, params: FU.MethodParams, grid: Sequence[float], *,
                  image_id: str, seq_id: str, sync: Callable[[], None] = _nosync) -> tuple[Any, ...]:
    """Coarse pass + ``frame_arms``: the one per-frame path of DEV-real frames and of the R1 (e) DEV-synth frames."""
    sync()
    t0 = time.perf_counter()
    llr_c, road_c, n_c = V01B.coarse_pass(runner, img)
    sync()
    t1 = time.perf_counter()
    x_z = FU.zoomed_input(runner, img)
    rec, maps, ctx, arm_rects = frame_arms(runner, x_z, llr_c, road_c, lbl, params, grid, image_id=image_id,
                                           seq_id=seq_id, sync=sync)
    rec.update({"n_win_coarse": n_c, "lat_coarse_ms": round((t1 - t0) * 1e3, 1)})
    return rec, maps, ctx, arm_rects, llr_c, x_z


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


def strip_timing(d: Any, keys: frozenset[str]) -> Any:
    if isinstance(d, dict):
        return {k: strip_timing(v, keys) for k, v in d.items() if k not in keys}
    if isinstance(d, list):
        return [strip_timing(v, keys) for v in d]
    return d


def same_json(a: Any, b: Any, keys: frozenset[str]) -> bool:
    """Exact JSON equality, NaN == NaN (H-g1 R1 false positive, iter #22), the given timing keys excluded."""
    return (json.dumps(strip_timing(a, keys), sort_keys=True, allow_nan=True)
            == json.dumps(strip_timing(b, keys), sort_keys=True, allow_nan=True))


def _missing() -> Any:
    return "<missing>"


def z1_compare(new: Mapping[str, Any], pinned: Mapping[str, Any]) -> dict[str, Any]:
    """(d) the recomputed ``z = 1`` roi-exact record == the pinned D1 ``z1-roi`` record, on every key (timing excluded);
    a key present on one side only is a mismatch."""
    keys = sorted((set(new) | set(pinned)) - TIMING_KEYS_D)
    bad = [k for k in keys if not same_json(new.get(k, _missing()), pinned.get(k, _missing()), TIMING_KEYS_D)]
    return {"equal": not bad and bool(keys), "mismatch": bad}


def cut_prefix(rec: Mapping[str, Any], n: int) -> dict[str, Any]:
    """The frame record with every arm record cut to its first ``n`` thresholds (``seg`` is the only per-threshold
    field of ``make_record``)."""
    return {**rec, "arms": {a: {**r, "seg": r["seg"][:n]} for a, r in rec["arms"].items()}}


def r1e_compare(new: Mapping[str, Any], pinned: Mapping[str, Any], *, n_grid: int,
                n_prefix: int = N_PREFIX) -> dict[str, Any]:
    """(e) frame record on the long grid, cut to the prefix == the pinned DEV-synth frame record (timing excluded)."""
    n_new = sorted({len(r["seg"]) for r in new["arms"].values()})
    n_pin = sorted({len(r["seg"]) for r in pinned["arms"].values()})
    if n_new != [n_grid] or n_pin != [n_prefix]:
        return {"equal": False, "mismatch": ["n_thresholds"], "arms_mismatch": [], "n_thr": [n_new, n_pin]}
    a = cut_prefix(new, n_prefix)
    keys = sorted((set(a) | set(pinned)) - TIMING_KEYS_E)
    bad = [k for k in keys if not same_json(a.get(k, _missing()), pinned.get(k, _missing()), TIMING_KEYS_E)]
    bad_arms = sorted(x for x in set(a["arms"]) | set(pinned["arms"])
                      if not same_json(a["arms"].get(x), pinned["arms"].get(x), TIMING_KEYS_E))
    return {"equal": not bad and bool(keys), "mismatch": bad, "arms_mismatch": bad_arms, "n_thr": [n_new, n_pin]}


def load_z1roi(ids: Sequence[str], t_star: float) -> tuple[dict[str, dict[str, Any]], list[float]]:
    """Pinned D1 ``z1-roi`` records of ``ids`` + their thresholds (= ``D1.stored_thresholds(t*)``, ``t*`` at 65)."""
    import g2_d1_oracle_resolution as D1
    from roadobs.frame_records import read_shard

    p = WS / Z1ROI_PATH
    if sha256_file(p) != Z1ROI_SHA256:
        raise RuntimeError(f"{p}: sha256 != pin")
    sh = read_shard(p)
    thr, ti = D1.stored_thresholds(t_star)
    if not (sh["manifest_sha256"] == MANIFEST_SHA256 and sh["worker_git_dirty"] is False and float(sh["z"]) == 1.0
            and sh["mode"] == "roi-exact" and int(sh["t_star_index"]) == ti == Z1ROI_T_INDEX
            and sh["thresholds"] == thr and sh["t_star"] == t_star):
        raise RuntimeError("D1 z1-roi header differs from the pin (manifest / clean worker / z / mode / t* / grid)")
    want = set(ids)
    out = {r["image_id"]: r for r in sh["records"] if r["image_id"] in want}
    if set(out) != want:
        raise RuntimeError(f"z1-roi records missing for {sorted(want - set(out))}")
    return out, thr


def z1_record(runner: Any, it: Mapping[str, Any], remap: Mapping[str, int], thresholds: list[float]) -> dict[str, Any]:
    """The D1 baseline producer, unchanged (``z = 1``, roi-exact)."""
    import g2_d1_oracle_resolution as D1

    return D1._score_frame(runner, dict(it), dict(remap), 1.0, False, thresholds)[0]


def load_devsynth_r1e(k: int) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """DEV-synth manifest, items and pinned frame records of the R1 frames (first ``N_R1``) of DEV-synth shard ``k``.
    Refuses a pin / header mismatch and any producer file (other than this driver) that changed since that run."""
    from roadobs.frame_records import read_shard

    raw, items = V01B.load_manifest()
    p = WS / DS_ARMS_DIR / f"shard-{k:02d}of{len(DS_SHARD_SHA256):02d}.json.gz"
    if sha256_file(p) != DS_SHARD_SHA256[k]:
        raise RuntimeError(f"{p}: sha256 != pin")
    sh = read_shard(p)
    r1_ids = [x["image_id"] for x in sh["R1"]["a"]]
    same_code = {f: s for f, s in sh["code_sha256"].items() if f != DS_DRIVER}
    changed = sorted(f for f, s in same_code.items() if sha256_file(WS / f) != s)
    if changed:
        raise RuntimeError(f"producer files changed since the pinned DEV-synth run: {changed}")
    if not (sh["manifest_sha256"] == V01B.MANIFEST_SHA256 and sh["worker_git_dirty"] is False and sh["all_ok"] is True
            and sh["cal_thresholds"] == GM.cal_grid() and list(sh["arms"]) == list(AR.ARM_ORDER)
            and sh["fit_json_sha256"] == FU.FIT_JSON_SHA256 and int(sh["shard_index"]) == k
            and r1_ids == list(sh["image_ids"][:N_R1]) and len(r1_ids) == N_R1):
        raise RuntimeError(f"{p}: header differs from the audited DEV-synth run")
    recs = sh["records"][:N_R1]
    if [r["image_id"] for r in recs] != r1_ids:
        raise RuntimeError(f"{p}: first records != R1 frames")
    by_id = {it["image_id"]: it for it in items}
    src = {"path": str(p.relative_to(WS)), "sha256": DS_SHARD_SHA256[k], "image_ids": r1_ids,
           "worker_git_sha": sh["worker_git_sha"], "same_code_sha256": same_code}
    return raw, [by_id[i] for i in r1_ids], recs, src


# --------------------------------------------------------------------------------------------------- GPU worker
def out_paths(k: int) -> tuple[Path, Path]:
    d = ws_path(OUT_DIR) / TAG
    sfx = f"{k:02d}of{NUM_SHARDS:02d}"
    return d / f"shard-{sfx}.json.gz", d / f"worker-{sfx}.json"


def r1_ok_of(r1: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, bool]:
    return {k: bool(v) and all(x["equal"] is True for x in v) for k, v in r1.items()}


def make_header(plan: Mapping[str, Any], k: int, grid: Sequence[float], params: Mapping[str, FU.MethodParams],
                t_star: float, r1: Mapping[str, Any], frames_ok: bool, code_sha256: Mapping[str, str],
                git_sha: str, git_dirty: Any, **extra: Any) -> dict[str, Any]:
    """Shard header in the contract of ``method_v01c_analyze.check_arm_shards`` (split ``dev-real``)."""
    r1_ok = r1_ok_of(r1)
    return {"step": STEP, "tag": TAG, "split": SPLIT, "plan_sha256": plan["plan_sha256"],
            "manifest_sha256": MANIFEST_SHA256, "shard_index": k, "num_shards": NUM_SHARDS,
            "image_ids": list(plan["shards"][k]), "arms": list(AR.ARM_ORDER), "deployable": list(AR.DEPLOYABLE),
            "cal_thresholds": list(grid), "grid": "grid_v01c.arm_grid", "n_prefix": N_PREFIX, "fold": FOLD,
            "acc_budget_bytes": AR.ACC_BUDGET_BYTES, "params": {f: asdict(v) for f, v in params.items()},
            "fit_json_sha256": FU.FIT_JSON_SHA256, "R1": dict(r1), "R1_ok": r1_ok,
            "all_ok": bool(frames_ok and set(r1_ok) == set("abcde") and all(r1_ok.values())), "t_star": t_star,
            "code_sha256": dict(code_sha256), "worker_git_sha": git_sha, "worker_git_dirty": git_dirty, **extra}


def worker(args: argparse.Namespace) -> int:
    import g2_d1_oracle_resolution as D1

    D1._worker_env()
    import torch

    from roadobs.frame_records import write_shard
    from roadobs.tracking import git_state

    git_sha, git_dirty = git_state(WS)
    require_clean(git_dirty, "worker")
    grid = GV.arm_grid()
    if grid[:N_PREFIX] != GM.cal_grid():
        raise AssertionError("arm_grid prefix != cal_grid")
    params = {f: FU.load_params(f) for f in (FOLD, *CITIES)}
    t_star, t_src = D1.load_t_star()
    ds_raw, ds_items, ds_pinned, ds_src = load_devsynth_r1e(args.shard)
    raw, items = load_manifest()
    plan = plan_from_items(items)
    ids = plan["shards"][args.shard]
    by_id = {it["image_id"]: it for it in items}
    z1_pinned, z1_thr = load_z1roi(ids[:N_R1], t_star)
    remap, ds_remap = raw.get("label_remap", {}), ds_raw.get("label_remap", {})
    runner = D1._load_runner()
    torch.cuda.reset_peak_memory_stats()
    sync = torch.cuda.synchronize
    r1: dict[str, list[dict[str, Any]]] = {k: [] for k in "abcde"}
    t_run = time.time()

    def abort(n_done: int, where: str) -> int:
        args.worker_out.parent.mkdir(parents=True, exist_ok=True)
        args.worker_out.write_text(json.dumps({"kind": "v01c-arms-shard", "split": SPLIT, "shard_index": args.shard,
                                               "aborted_after": n_done, "aborted_in": where, "R1": r1,
                                               "R1_ok": r1_ok_of(r1), "all_ok": False, "worker_git_sha": git_sha,
                                               "worker_git_dirty": git_dirty}, indent=1, default=str) + "\n",
                                   encoding="utf-8")
        print(json.dumps({"aborted": f"R1 failed ({where})", "R1": r1}, default=str), flush=True)
        return 2

    # R1 (e) first: the audited DEV-synth frames on arm_grid(), before any DEV-real frame is read
    for it, pin in zip(ds_items, ds_pinned, strict=True):
        img, lbl = load_frame(it, ds_remap)
        rec, maps, *_ = process_frame(runner, img, lbl, params[it["city"]], grid, image_id=it["image_id"],
                                      seq_id=it["seq_id"], sync=sync)
        rec["city"] = it["city"]
        r1["e"].append({"image_id": it["image_id"], **r1e_compare(rec, pin, n_grid=len(grid))})
        print(f"[v01c-real shard {args.shard}] R1 e {it['image_id']}: {r1['e'][-1]['equal']} "
              f"{r1['e'][-1]['mismatch']} {r1['e'][-1]['arms_mismatch']}", flush=True)
        del maps, rec
        if not r1["e"][-1]["equal"]:
            return abort(0, "e")
    frames: list[dict[str, Any]] = []
    p = params[FOLD]
    for n, iid in enumerate(ids, 1):
        it = by_id[iid]
        img, lbl = load_frame(it, remap)
        rec, maps, ctx, arm_rects, llr_c, x_z = process_frame(runner, img, lbl, p, grid, image_id=iid,
                                                              seq_id=it["seq_id"], sync=sync)
        if n <= N_R1:
            r1["a"].append({"image_id": iid, **r1_candidates(runner, img, x_z)})
            r1["b"].append({"image_id": iid, **r1_alone(runner, x_z, ctx.g_c, arm_rects, p, maps)})
            r1["c"].append({"image_id": iid, **r1_coarse(runner, img, llr_c)})
            r1["d"].append({"image_id": iid, **z1_compare(z1_record(runner, it, remap, z1_thr), z1_pinned[iid])})
            print(f"[v01c-real shard {args.shard}] R1 {iid}: " + " ".join(f"{k}={r1[k][-1]['equal']}" for k in "abcd"),
                  flush=True)
            if not all(r1[k][-1]["equal"] for k in "abcd"):          # fail fast: no GPU hours on a broken invariant
                return abort(n, "abcd")
        del maps, x_z, llr_c
        frames.append(rec)
        print(f"[v01c-real shard {args.shard}] {n}/{len(ids)} {iid} fwd={rec['n_forward_shared']} "
              f"groups={len(rec['groups'])} fine={rec['lat_fine_shared_ms'] / 1e3:.1f}s "
              f"sel={rec['cpu_select_ms'] / 1e3:.1f}s rec={rec['cpu_record_ms'] / 1e3:.1f}s "
              f"elapsed={(time.time() - t_run) / 60:.1f}min", flush=True)
    shard_path, _ = out_paths(args.shard)
    header = make_header(plan, args.shard, grid, params, t_star, r1, len(frames) == len(ids),
                         {f: sha256_file(WS / f) for f in CODE_FILES}, git_sha, git_dirty, **t_src,
                         r1e_source=ds_src, r1d_source={"path": str(Z1ROI_PATH), "sha256": Z1ROI_SHA256,
                                                        "t_star_index": Z1ROI_T_INDEX},
                         worker_queue_job=os.environ.get("ROADOBS_JOB_ID"),
                         vram_peak_alloc_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                         vram_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2 ** 30,
                         wall_s=round(time.time() - t_run, 1), provenance_runner=runner.provenance)
    sha = write_shard(shard_path, header, frames)
    out = {"kind": "v01c-arms-shard", "split": SPLIT, "shard_path": str(shard_path.relative_to(WS)),
           "shard_sha256": sha, "shard_index": args.shard, "n_frames": len(frames), "R1_ok": header["R1_ok"],
           "all_ok": header["all_ok"], "worker_git_sha": git_sha, "worker_git_dirty": git_dirty,
           "wall_s": header["wall_s"]}
    args.worker_out.parent.mkdir(parents=True, exist_ok=True)
    args.worker_out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out), flush=True)
    return 0 if header["all_ok"] else 1


# --------------------------------------------------------------------------------------------------- Forge (blind)
FORGE_STAGE: Final[str] = "debug"
FORGE_TAGS: Final[tuple[str, ...]] = ("method:voi", f"step:{STEP}", "arms", "dev-real")
FORGE_CFG_KEYS: Final[tuple[str, ...]] = ("step", "tag", "plan_sha256", "shard_index", "num_shards", "arms", "fold",
                                          "fit_json_sha256", "acc_budget_bytes", "worker_git_sha", "worker_git_dirty",
                                          "worker_queue_job", "code_sha256", "R1_ok", "r1e_source", "r1d_source")


def forge_config(sh: Mapping[str, Any], shard_sha256: str) -> dict[str, Any]:
    cfg = {k: sh[k] for k in FORGE_CFG_KEYS}
    cfg.update({"worker_manifest_sha256": sh["manifest_sha256"], "shard_sha256": shard_sha256,
                "n_thresholds": len(sh["cal_thresholds"]),
                "logged": "integrity, cost, geometry, latency only; outcomes only from method_v01c_analyze (R3)"})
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
        rows.append({"image_id": f["image_id"], "seq_id": f["seq_id"], "fold": f["fold"], "v_h": c["v_h"],
                     "v_h_ok": c["v_h_ok"], "roi_src": c["roi_src"], "n_rows_clip_lo": c["n_rows_clip_lo"],
                     "n_forward_shared": f["n_forward_shared"], "n_windows_union": f["n_windows_union"],
                     "n_groups": len(f["groups"]), "lat_coarse_ms": f["lat_coarse_ms"],
                     "lat_fine_shared_ms": f["lat_fine_shared_ms"], "cpu_select_ms": f["cpu_select_ms"],
                     "cpu_record_ms": f["cpu_record_ms"]})
    return rows


def _check_prov(prov: Any) -> None:
    require_clean(prov.git_dirty, "upload")
    if prov.manifest_sha256 != MANIFEST_SHA256:
        raise RuntimeError(f"manifest sha mismatch: provenance {prov.manifest_sha256}")


def forge_upload(sh: Mapping[str, Any], shard_file: Path, shard_sha256: str, prov: Any, *, task: str, agent: str,
                 mode: str, negative_reason: str | None = None, run_dir: Path | None = None
                 ) -> tuple[str | None, str | None]:
    from roadobs.tracking import ForgeRun

    _check_prov(prov)
    require_clean(sh["worker_git_dirty"], "worker")
    if sh["manifest_sha256"] != MANIFEST_SHA256:
        raise RuntimeError(f"manifest sha mismatch: worker {sh['manifest_sha256']}")
    metrics = shard_metrics(sh)
    if not blind_ok(list(metrics)):
        raise RuntimeError("outcome statistic in the blind summary")
    nan_keys = tuple(k for k, v in metrics.items() if isinstance(v, float) and math.isnan(v))
    with ForgeRun(stage=FORGE_STAGE, task_id=task, agent=agent, split=FORGE_SPLIT, prereg_id="METHOD",
                  provenance=prov, config=forge_config(sh, shard_sha256), mode=mode, run_dir=run_dir,  # type: ignore[arg-type]
                  tags=FORGE_TAGS) as run:
        run.log_artifact_file(shard_file, name=f"{task}-records", artifact_type="v01c-arm-records")
        if negative_reason:
            run.mark_negative(negative_reason)
        run.finalize(n_evaluated=len(sh["records"]), n_manifest=len(sh["image_ids"]),
                     metrics={k: v for k, v in metrics.items() if k not in ("n_evaluated", "n_expected")},
                     per_image=per_image_rows(sh), allow_nan_keys=nan_keys)
        ids = (run.run_id, run.url)
    return ids


def forge_negative(reason: str, info: Mapping[str, float], prov: Any, *, task: str, agent: str, mode: str,
                   run_dir: Path | None = None) -> tuple[str | None, str | None]:
    """An attempt that ended without a checked shard (R1 abort / worker crash), tagged ``negative`` (audit #38 obs. 1).
    Counts 1 / 1 = this attempt (ForgeRun refuses an empty manifest); integrity keys only."""
    from roadobs.tracking import ForgeRun

    _check_prov(prov)
    metrics = {k: float(v) for k, v in info.items()}
    if not blind_ok(list(metrics)):
        raise RuntimeError("outcome statistic in the negative summary")
    cfg = {"step": STEP, "tag": TAG, "attempt": "negative", "attempt_reason": reason[:500],
           "counts": "1/1 = this attempt, no evaluation"}
    with ForgeRun(stage=FORGE_STAGE, task_id=task, agent=agent, split=FORGE_SPLIT, prereg_id="METHOD",
                  provenance=prov, config=cfg, mode=mode, run_dir=run_dir, tags=(*FORGE_TAGS, "attempt-failed")  # type: ignore[arg-type]
                  ) as run:
        run.mark_negative(reason)
        run.finalize(n_evaluated=1, n_manifest=1, metrics=metrics)
        ids = (run.run_id, run.url)
    return ids


def check_shard(sh: Mapping[str, Any], ids: Sequence[str]) -> dict[str, Any]:
    recs = sh["records"]
    grid = GV.arm_grid()
    cov = [r["image_id"] for r in recs] == list(ids) == list(sh["image_ids"])
    hdr = (sh["manifest_sha256"] == MANIFEST_SHA256 and sh["cal_thresholds"] == grid
           and sh["arms"] == list(AR.ARM_ORDER) and sh["fit_json_sha256"] == FU.FIT_JSON_SHA256
           and set(sh["R1_ok"]) == set("abcde") and sh["split"] == SPLIT)
    integ = all(set(r["arms"]) == set(AR.ARM_ORDER) and all(len(a["seg"]) == len(grid) for a in r["arms"].values())
                and len({a["n_pos"] for a in r["arms"].values()}) == 1 and r["fold"] == FOLD for r in recs)
    return {"coverage_ok": cov, "header_ok": hdr, "integrity_ok": integ,
            "all_ok": bool(cov and hdr and integ and sh["all_ok"])}


def shard(args: argparse.Namespace) -> int:
    import g2_d1_oracle_resolution as D1
    from roadobs.frame_records import read_shard

    shard_path, wj = out_paths(args.shard)
    task = f"METHOD-{STEP}-{TAG}-shard{args.shard:02d}of{NUM_SHARDS:02d}"
    rc = 0
    if not args.upload_only:
        wj.unlink(missing_ok=True)
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--shard", str(args.shard),
               "--worker-out", str(wj)]
        rc = subprocess.run(cmd, cwd=str(WS)).returncode
        if not wj.exists():
            try:
                rid = forge_negative(f"worker exited rc={rc} without a worker JSON", {"worker_rc": rc},
                                     D1.provenance(MANIFEST), task=task, agent=args.agent, mode=args.mode)
                print(f"[{STEP}] negative attempt logged: {rid}", flush=True)
            except Exception as e:  # noqa: BLE001  (the queue log keeps the attempt either way)
                print(f"[{STEP}] NEGATIVE UPLOAD FAILED: {type(e).__name__}: {e}", flush=True)
            raise SystemExit(rc or 1)
    d = json.loads(wj.read_text(encoding="utf-8"))
    if "aborted_after" in d:
        print(json.dumps({"aborted_after": d["aborted_after"], "aborted_in": d["aborted_in"], "R1": d["R1"]},
                         default=str), flush=True)
        info = {"aborted_after": d["aborted_after"], "worker_rc": rc,
                **{f"R1{k}_ok": float(v) for k, v in d["R1_ok"].items()}}
        rid = forge_negative(f"R1 failed ({d['aborted_in']}) after {d['aborted_after']} DEV-real frames", info,
                             D1.provenance(MANIFEST), task=task, agent=args.agent, mode=args.mode)
        print(f"[{STEP}] negative attempt logged: {rid}", flush=True)
        return rc or 2
    if sha256_file(WS / d["shard_path"]) != d["shard_sha256"]:
        raise RuntimeError("shard file changed since the worker wrote it")
    sh = read_shard(WS / d["shard_path"])
    _raw, items = load_manifest()
    chk = check_shard(sh, plan_from_items(items)["shards"][args.shard])
    print(json.dumps({"checks": chk, "R1_ok": sh["R1_ok"]}), flush=True)
    rc = rc or (0 if chk["all_ok"] else 1)
    neg = None if chk["all_ok"] else f"shard checks failed: {chk}"
    run_id, url = forge_upload(sh, WS / d["shard_path"], d["shard_sha256"], D1.provenance(MANIFEST), task=task,
                               agent=args.agent, mode=args.mode, negative_reason=neg)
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


def _ms_keys(d: Any) -> set[str]:
    if isinstance(d, dict):
        return {k for k in d if "ms" in k.split("_")} | {x for v in d.values() for x in _ms_keys(v)}
    if isinstance(d, list):
        return {x for v in d for x in _ms_keys(v)}
    return set()


def self_test() -> dict[str, Any]:
    import faulthandler

    import torch

    import g2_d1_oracle_resolution as D1
    import method_v01c_analyze as A
    from roadobs.frame_records import read_shard, write_shard
    from roadobs.tracking import ContractError, Provenance

    faulthandler.dump_traceback_later(900, exit=False)
    torch.set_num_threads(4)
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    H, Wd = W.H_IMG, W.W_IMG
    t_all = time.perf_counter()

    # --- pins shared with the analyzer and the D1 driver; plan on the real DEV-real id list (no frame read) ---
    real = A.SPLITS["dev-real"]
    checks["pins_eq_analyzer"] = (MANIFEST_SHA256 == real["manifest_sha256"] and str(MANIFEST) == real["manifest"]
                                  and Path(real["arms_dir"]) == OUT_DIR / TAG and str(Z1ROI_PATH) == real["base_path"]
                                  and Z1ROI_SHA256 == real["base_sha256"] and Z1ROI_T_INDEX == real["base_t_index"]
                                  and DS_SHARD_SHA256 == A.SPLITS["dev-synth"]["arms_shards"]
                                  and D1.DEFAULT_MANIFEST == MANIFEST and A.DRIVER == DS_DRIVER
                                  and sha256_file(WS / "src/roadobs/method/grid_v01c.py") == A.GRID_V01C_SHA256)
    checks["ds_pins_eq_worker_json"] = all(
        json.loads((WS / DS_ARMS_DIR / f"worker-{k:02d}of04.json").read_text())["shard_sha256"] == s
        for k, s in DS_SHARD_SHA256.items())
    _raw, ritems = load_manifest()
    rids = [it["image_id"] for it in ritems]
    pl = plan_from_items(ritems)
    checks["plan_real_contiguous_cover"] = ([i for s in pl["shards"] for i in s] == rids and len(rids) == 229
                                            and [len(s) for s in pl["shards"]] == [57, 57, 58, 57]
                                            and plan_from_items(ritems)["plan_sha256"] == pl["plan_sha256"])
    info["plan_sha256"] = pl["plan_sha256"]
    checks["plan_refuses_dup"] = _raises(lambda: plan_from_items(ritems + ritems[:1]), ValueError)
    checks["clean_guard"] = all(_raises(lambda d=d: require_clean(d, "t"), RuntimeError) for d in (True, None, "x")) \
        and not _raises(lambda: require_clean(False, "t"), RuntimeError)
    grid101 = GV.arm_grid()
    checks["grid_101_prefix_cal"] = len(grid101) == 101 and grid101[:N_PREFIX] == GM.cal_grid()

    # --- per-frame path on the fusion stand-in at the real geometry, final fold; short grids p (7) / x (11) ---
    params = FU.load_params(FOLD)
    s_c, road, gt = AR._synthetic(0)
    lbl = np.full((H, Wd), 255, np.uint8)
    lbl[road | gt] = 0
    lbl[gt] = 1
    r = FU._Stub(window=W.WINDOW, stride=W.STRIDE)
    img = np.full((H, Wd, 3), 128, dtype=np.uint8)
    img[gt] = 250
    grid_p = GM.cal_grid()[::8]
    grid_x = grid_p + [8.0, 16.0, 24.0, 48.0]
    checks["short_grids_in_arm_grid"] = all(t in grid101 for t in grid_x) and grid_x[:len(grid_p)] == grid_p
    t0 = time.perf_counter()
    rec_x, maps, ctx, arm_rects, llr_c, x_z = process_frame(r, img, lbl, params, grid_x, image_id="syn", seq_id="s")
    info["frame_s"] = round(time.perf_counter() - t0, 1)
    rec_p = process_frame(r, img, lbl, params, grid_p, image_id="syn", seq_id="s")[0]
    info["n_forward_shared"] = rec_x["n_forward_shared"]
    sel_ref = AR.select_arms(AR.coarse_context(s_c, road, params), params, AR.ARM_ORDER, gt)
    checks["frame_all_arms_on_grid"] = (list(rec_x["arms"]) == list(AR.ARM_ORDER) and rec_x["fold"] == FOLD
                                        and all(len(a["seg"]) == len(grid_x) for a in rec_x["arms"].values()))
    checks["frame_costs"] = all(maps[a].cost == sel_ref[a]["cost"] == rec_x["selection"]["arms"][a]["cost"]
                                for a in AR.ARM_ORDER) and maps["uniform_K41"].cost == 44
    checks["frame_maps_finite_and_fused"] = all(np.isfinite(m.g).all() for m in maps.values()) and bool(
        np.array_equal(maps["voi_K18"].g[~maps["voi_K18"].fine], ctx.g_c[~maps["voi_K18"].fine]))
    checks["frame_gt_shared"] = len({a["n_pos"] for a in rec_x["arms"].values()}) == 1 and \
        rec_x["arms"]["sahi"]["n_pos"] == int(gt.sum())
    checks["frame_timing_fields"] = all(rec_x[k] >= 0 for k in ("cpu_select_ms", "lat_fine_shared_ms", "cpu_record_ms",
                                                                 "lat_coarse_ms")) and rec_x["n_win_coarse"] == W.N_COARSE

    # --- R1 (e) on the stand-in: the long-grid record cut to the prefix == the short-grid record (timing differs) ---
    e_ok = r1e_compare(rec_x, rec_p, n_grid=len(grid_x), n_prefix=len(grid_p))
    checks["r1e_long_cut_eq_short"] = e_ok["equal"] and not e_ok["arms_mismatch"]
    bad_fp = copy.deepcopy(rec_p)
    bad_fp["arms"]["voi_K41"]["seg"][3]["fp"][0] += 1
    bad_sel = copy.deepcopy(rec_p)
    bad_sel["selection"]["arms"]["voi_K18"]["rects"][0][0] += 8
    bad_fwd = {**copy.deepcopy(rec_p), "n_forward_shared": rec_p["n_forward_shared"] + 1}
    extra = {**copy.deepcopy(rec_x), "unexpected": 1}
    tim = copy.deepcopy(rec_p)
    tim["cpu_record_ms"] = -1.0
    tim["selection"]["arms"]["sahi"]["deploy_cpu_ms"] = -1.0
    tim["arms"]["band"]["record_cpu_ms"] = -1.0
    tim["selection"]["context"]["cpu_ms_geom"] = -1.0
    ce = {k: r1e_compare(rec_x, v, n_grid=len(grid_x), n_prefix=len(grid_p))
          for k, v in (("fp", bad_fp), ("sel", bad_sel), ("fwd", bad_fwd), ("tim", tim))}
    checks["r1e_catches_changes"] = (ce["fp"]["arms_mismatch"] == ["voi_K41"] and ce["sel"]["mismatch"] == ["selection"]
                                     and ce["fwd"]["mismatch"] == ["n_forward_shared"]
                                     and r1e_compare(extra, rec_p, n_grid=len(grid_x),
                                                     n_prefix=len(grid_p))["mismatch"] == ["unexpected"])
    checks["r1e_ignores_timing_only"] = ce["tim"]["equal"]
    checks["r1e_refuses_wrong_lengths"] = (not r1e_compare(rec_p, rec_p, n_grid=len(grid_x), n_prefix=len(grid_p))["equal"]
                                           and not r1e_compare(rec_x, rec_x, n_grid=len(grid_x),
                                                               n_prefix=len(grid_p))["equal"])

    # --- R1 (a) / (b) / (c) on the stand-in (the real code paths of the GPU checks) + negative witnesses ---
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
    ra = r1_candidates(r, img, x_z)
    checks["r1a_candidates_eq_zoom_score"] = ra["equal"] and ra["n_windows"] == 276 and ra["max_abs"] == 0.0
    checks["r1c_coarse_eq_zoom_score"] = r1_coarse(r, img, llr_c)["equal"] and not r1_coarse(r, img, llr_c + 1e-6)["equal"]
    del x_z

    # --- R1 (e) sources: the 4 pinned DEV-synth shards (8 audited R1 frames), timing-key set on a real record ---
    t0 = time.perf_counter()
    srcs = [load_devsynth_r1e(k) for k in range(len(DS_SHARD_SHA256))]
    info["r1e_load_s"] = round(time.perf_counter() - t0, 1)
    e_ids = [i for s in srcs for i in s[3]["image_ids"]]
    checks["r1e_sources_8_audited_frames"] = (len(e_ids) == len(set(e_ids)) == 8
                                              and all([it["image_id"] for it in s[1]] == s[3]["image_ids"]
                                                      for s in srcs)
                                              and all(len(s[3]["same_code_sha256"]) == 9 for s in srcs))
    info["r1e_frames"] = e_ids
    pin0 = srcs[0][2][0]
    info["ms_keys_real"] = sorted(_ms_keys(pin0))
    checks["timing_keys_eq_real_ms_keys"] = _ms_keys(pin0) == set(TIMING_KEYS_E) and \
        all(_ms_keys(rr) <= set(TIMING_KEYS_E) for s in srcs for rr in s[2])
    ext = copy.deepcopy(pin0)
    for a in ext["arms"].values():
        a["seg"] = a["seg"] + [copy.deepcopy(a["seg"][-1]) for _ in range(len(grid101) - N_PREFIX)]
        a["record_cpu_ms"] = 0.0
    ext["selection"]["arms"]["voi_K41"]["select_cpu_ms"] = 0.0
    checks["r1e_real_record_prefix_eq"] = r1e_compare(ext, pin0, n_grid=len(grid101))["equal"]
    ext_bad = copy.deepcopy(ext)
    ext_bad["arms"]["uniform_K18"]["seg"][N_PREFIX - 1]["tp"][0] += 1
    ext_tail = copy.deepcopy(ext)
    ext_tail["arms"]["uniform_K18"]["seg"][N_PREFIX]["tp"][0] += 1        # beyond the prefix: not compared by design
    ext_ctx = copy.deepcopy(ext)
    ext_ctx["selection"]["context"]["v_h"] = float(np.nextafter(ext_ctx["selection"]["context"]["v_h"], np.inf))
    checks["r1e_real_catches"] = (r1e_compare(ext_bad, pin0, n_grid=len(grid101))["arms_mismatch"] == ["uniform_K18"]
                                  and r1e_compare(ext_tail, pin0, n_grid=len(grid101))["equal"]
                                  and r1e_compare(ext_ctx, pin0, n_grid=len(grid101))["mismatch"] == ["selection"])
    del srcs, ext, ext_bad, ext_tail, ext_ctx

    # --- R1 (d) sources: the pinned D1 z1-roi records of the R1 frames of the 4 DEV-real shards ---
    t_star, _ = D1.load_t_star()
    d_ids = [i for s in pl["shards"] for i in s[:N_R1]]
    z1p, z1_thr = load_z1roi(d_ids, t_star)
    checks["r1d_z1roi_loaded"] = (sorted(z1p) == sorted(d_ids) and len(z1_thr) == 66 and z1_thr[Z1ROI_T_INDEX] == t_star
                                  and all(len(x["seg"]) == 66 and x["z"] == 1.0 for x in z1p.values()))
    zr = z1p[d_ids[0]]
    rt = {**copy.deepcopy(zr), "lat_ms": 1.0, "record_cpu_ms": -1.0}
    z_ulp = copy.deepcopy(zr)
    z_ulp["score_roi"][1] = float(np.nextafter(z_ulp["score_roi"][1], np.inf))
    z_nw = {**copy.deepcopy(zr), "n_windows": zr["n_windows"] + 1}
    z_miss = {k: v for k, v in zr.items() if k != "n_filled_native"}
    checks["r1d_equal_modulo_timing"] = z1_compare(rt, zr)["equal"]
    checks["r1d_catches_change"] = (z1_compare(z_ulp, zr)["mismatch"] == ["score_roi"]
                                    and z1_compare(z_nw, zr)["mismatch"] == ["n_windows"]
                                    and z1_compare(z_miss, zr)["mismatch"] == ["n_filled_native"])
    checks["nan_eq_nan"] = same_json({"x": float("nan")}, {"x": float("nan")}, TIMING_KEYS_D) and \
        not same_json({"x": 1.0}, {"x": 2.0}, TIMING_KEYS_D)

    # --- the header honours the analyzer contract (check_arm_shards on the 4 planned shards, minimal records) ---
    folds = {f: FU.load_params(f) for f in (FOLD, *CITIES)}
    code = {f: sha256_file(WS / f) for f in CODE_FILES}
    r1_true = {k: [{"image_id": "x", "equal": True}] for k in "abcde"}

    def _hdr(k: int, r1x: Mapping[str, Any] = r1_true, grid: Sequence[float] = grid101) -> dict[str, Any]:
        h = make_header(pl, k, grid, folds, t_star, r1x, True, code, "0" * 40, False)
        return {**h, "records": [{"image_id": i} for i in pl["shards"][k]]}

    # pin-state agnostic (audit #38 obs. 1: the driver sha may be pinned in the analyzer BEFORE the GPU job): the
    # analyzer holds either no pin or exactly this file; acceptance / refusal are checked on explicit configs
    cfg_pinned = {**real, "producer_sha256": {**real["producer_sha256"], DS_DRIVER: code[DS_DRIVER]}}
    cfg_unpinned = {**real, "producer_sha256": {**real["producer_sha256"], DS_DRIVER: None}}
    cfg_other = {**real, "producer_sha256": {**real["producer_sha256"], DS_DRIVER: "d" * 64}}
    checks["analyzer_driver_pin_none_or_self"] = real["producer_sha256"][DS_DRIVER] in (None, code[DS_DRIVER])

    def _acc(shs: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any]) -> bool:
        try:
            A.check_arm_shards(shs, cfg, rids, check_git=False)
            return True
        except SystemExit as e:
            info.setdefault("analyzer_refusals", []).append(str(e)[:120])
            return False

    good4 = [_hdr(k) for k in range(NUM_SHARDS)]
    r1_no_e = {k: v for k, v in r1_true.items() if k != "e"}
    r1_bad_e = {**r1_true, "e": [{"image_id": "x", "equal": False}]}
    checks["header_accepted_by_analyzer"] = _acc(good4, cfg_pinned) and good4[0]["all_ok"] is True
    checks["header_refusals_by_analyzer"] = (
        not _acc(good4, cfg_unpinned)                                            # driver not pinned => refused
        and not _acc(good4, cfg_other)                                           # another driver pinned => refused
        and not _acc([_hdr(0, r1_no_e)] + good4[1:], cfg_pinned)
        and not _acc([_hdr(0, r1_bad_e)] + good4[1:], cfg_pinned)
        and not _acc([_hdr(k, grid=GM.cal_grid()) for k in range(NUM_SHARDS)], cfg_pinned))
    checks["header_all_ok_needs_e"] = (make_header(pl, 0, grid101, folds, t_star, r1_no_e, True, code, "0" * 40,
                                                   False)["all_ok"] is False
                                       and make_header(pl, 0, grid101, folds, t_star, r1_true, False, code, "0" * 40,
                                                       False)["all_ok"] is False)

    # --- shard round trip + checks + blind Forge upload / negative attempt end to end (ForgeRun disabled) ---
    ids = pl["shards"][0][:2]
    pl2 = {**pl, "shards": [ids] + pl["shards"][1:]}
    hd = make_header(pl2, 0, grid101, folds, t_star, r1_true, True, code, "0" * 40, False, r1e_source={"x": 1},
                     r1d_source={"y": 2}, worker_queue_job="j", vram_peak_alloc_gib=5.0, vram_peak_reserved_gib=6.0,
                     wall_s=1.0)
    prov = Provenance(git_sha="0" * 40, git_dirty=False, ckpt_sha256="c" * 64, manifest_sha256=MANIFEST_SHA256,
                      eval_sha="e" * 64, hashes_verified=True)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        sp = tdp / "shard.json.gz"
        sha = write_shard(sp, hd, [{**rec_x, "image_id": i} for i in ids])
        back = read_shard(sp)
        checks["shard_roundtrip"] = sha == sha256_file(sp) and [x["image_id"] for x in back["records"]] == ids
        c_bad = check_shard(back, ids)      # stand-in records carry 11 thresholds: flagged against the 101-grid
        checks["check_shard_flags_grid"] = not c_bad["integrity_ok"] and c_bad["coverage_ok"] and c_bad["header_ok"]
        checks["check_shard_flags_coverage"] = not check_shard(back, ids[::-1])["coverage_ok"]
        m = shard_metrics(back)
        info["summary_keys"] = len(m)
        checks["blind_summary"] = (blind_ok(list(m)) and "R1e_ok" in m and not blind_ok(["AP"])
                                   and not blind_ok(["f1_mean"]) and not blind_ok(["n_gt_small_fine_voi_K41"])
                                   and not blind_ok(["FPR95"]))

        def _run(fn: Callable[[], Any]) -> str:
            try:
                fn()
                return "ok"
            except ContractError as e:
                info.setdefault("contract_errors", []).append(str(e)[:200])
                return "contract"
            except RuntimeError:
                return "guard"

        def _up(s: Mapping[str, Any], pv: Any, neg: str | None = None) -> str:
            return _run(lambda: forge_upload(s, sp, sha, pv, task="selftest", agent="claude", mode="disabled",
                                             negative_reason=neg, run_dir=tdp / "wb"))

        cfg = forge_config(back, sha)
        dirty_prov = Provenance(**{**prov.as_config(), "git_dirty": True, "hash_problems": ()})
        checks["forge_upload_end_to_end"] = (_up(back, prov) == "ok" and _up(back, prov, "checks failed") == "ok"
                                             and "manifest_sha256" not in cfg
                                             and cfg["worker_manifest_sha256"] == MANIFEST_SHA256)
        checks["forge_guards"] = (_up({**back, "worker_git_dirty": True}, prov) == "guard"
                                  and _up({**back, "manifest_sha256": "x" * 64}, prov) == "guard"
                                  and _up(back, dirty_prov) == "guard")
        neg = {"aborted_after": 0.0, "worker_rc": 2.0, **{f"R1{k}_ok": 1.0 for k in "abcd"}, "R1e_ok": 0.0}
        checks["forge_negative_end_to_end"] = (
            _run(lambda: forge_negative("R1 failed (e) after 0 DEV-real frames", neg, prov, task="selftest-neg",
                                        agent="claude", mode="disabled", run_dir=tdp / "wbn")) == "ok"
            and _run(lambda: forge_negative("x", neg, dirty_prov, task="t", agent="claude", mode="disabled",
                                            run_dir=tdp / "wbn2")) == "guard"
            and _run(lambda: forge_negative("x", {"f1_mean": 0.5}, prov, task="t", agent="claude", mode="disabled",
                                            run_dir=tdp / "wbn3")) == "guard")
    info["total_s"] = round(time.perf_counter() - t_all, 1)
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
    p.add_argument("--mode", default="online", choices=("online", "offline"))     # decisive split: never 'disabled'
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
        _raw, items = load_manifest()
        pl = plan_from_items(items)
        est = [(len(s) * SEC_PER_FRAME_EST + N_R1 * (R1_SEC_PER_FRAME_EST + SEC_PER_FRAME_EST) + LOAD_SEC_EST) / 3600
               for s in pl["shards"]]
        print(json.dumps({"plan_sha256": pl["plan_sha256"], "n_frames": pl["n_frames"], "shards": [
            {"n": len(s), "est_hours": round(e, 2), "first": s[0], "last": s[-1]}
            for s, e in zip(pl["shards"], est, strict=True)]}, indent=1))
        return 0
    if args.cmd == "worker":
        return worker(args)
    return shard(args)


if __name__ == "__main__":
    raise SystemExit(main())
