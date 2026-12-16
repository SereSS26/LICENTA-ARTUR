#!/usr/bin/env python3
"""METHOD VoI / step V-01b: capture what the CPU fits of ``affine@z2`` and ``sigma(tau)`` need (AMD-METHOD-V-01b).

One GPU pass per frame of a fixed 1-in-2 subsample of DEV-synth v1 (manifest order, index % 2 == 0, 242 frames,
2 shards of contiguous halves). No score map is written (AGENTS.md section 1.3); only:

* ``row-hist-XXofYY.npz``: per-row class-conditional llr histograms at ``z = 2`` (``roadobs.method.row_hist``, the
  format the ``affine_z`` fits of H-g1 consumed at ``z_low`` / ``z = 1``) -> ``affine@z2`` per city fold.
* ``pairs-XXofYY.npz``: per frame, sparse cells keyed by ``(lq, kb, c)`` with the exact moments
  ``n, S_l, S_2, S_ll, S_22, S_l2`` (float64) of the raw coarse llr ``s_l`` (``z_low``) and fine llr ``s_2``
  (``z = 2``) over the cell's pixels. ``lq = rint(L_Q ln tau_c(v))`` (``tau_c`` = ``value_maps.tau_coarse`` with the
  coarse horizon), ``kb`` = bin of ``s_l`` (step ``PAIR_SB_STEP``, the conditioning on ``|g_c - t|``), ``c`` = label
  class (0 road, 1 obstacle). Since both calibrations are affine, the mean and variance of ``g_2 - g_c`` per
  ``tau`` cell follow exactly from these moments for ANY fold fit -> ``sigma(tau)``, ``sigma_bar`` (fit in V-01b-fit,
  CPU, leave-one-city-out).
* per frame (worker JSON / Forge table): coarse horizon ``v_h(z_low)`` + fit status, ``v_h(z=1)`` of H-tau1c and
  ``|diff|`` (audit iter #27 obs. 4), ROI pixel counts, fraction of GT obstacle pixels inside the coarse ROI (upper
  bound of every ROI arm), windows, latency.

Pixels of a cell: coarse ROI (``value_maps.coarse_roi(road_c)``, label-free; ``fallback_roi`` if no road) AND
``label != 255``. The ``z = 2`` pass is the ROI-exact window subset of ``zoom_oracle`` (exact on ``label != 255``),
so every counted ``s_2`` equals the exhaustive ``z = 2`` value. ``road_c`` = coarse ``sem_argmax == road`` read back
to native with nearest neighbour; if the coarse geometry fit fails, ``v_h`` = the pinned label-free fallback
(H-tau1c predicted-road fallback, ``method_g_fit``) and the frame is flagged.

R1 (GPU, first ``N_R1`` frames of each shard): the coarse llr of this driver (own replay with ``need_sem=True``) is
``torch.equal`` to ``zoom_oracle.zoom_score(runner, img, z_low)``.

Subcommands: ``shard`` (GPU, only through ``scripts/gpu_queue_runner.py``; spawns ``worker``, then uploads integrity
scalars + per-frame table to Forge, stage ``exp``), ``self-test`` (CPU, no model, no data), ``plan`` (CPU).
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
from pathlib import Path
from typing import Any, Final

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

import numpy as np  # noqa: E402

from roadobs.method import g_calib as G  # noqa: E402
from roadobs.method import row_hist as RH  # noqa: E402
from roadobs.method import tau as T  # noqa: E402
from roadobs.method import value_maps as VM  # noqa: E402
from roadobs.method import windows as W  # noqa: E402

STEP: Final[str] = "V-01b"
TAG: Final[str] = "devsynth-sub2-zlow-z2"
OUT_DIR: Final[Path] = Path("results/method/v01b")
MANIFEST: Final[Path] = Path("manifests/dev_synth_v1.json")
MANIFEST_SHA256: Final[str] = "303122aa2b560448020a0c6acf555b24912ca65d77f8b663146765ea6d77ccba"
SUBSAMPLE: Final[int] = 2                     # keep manifest index % SUBSAMPLE == 0
NUM_SHARDS: Final[int] = 2
Z_LOW: Final[float] = W.Z_LOW
Z_FINE: Final[float] = W.Z_FINE
ROAD_TRAIN_ID: Final[int] = 0
LABEL_VOID: Final[int] = 255
PAIR_SB_LO: Final[float] = RH.S_LO            # -40
PAIR_SB_HI: Final[float] = RH.S_HI            # +32
PAIR_SB_STEP: Final[float] = 0.5
PAIR_N_SB: Final[int] = int(round((PAIR_SB_HI - PAIR_SB_LO) / PAIR_SB_STEP))   # 144 interior; 0 / 145 = under/over
MOMENTS: Final[tuple[str, ...]] = ("n", "S_l", "S_2", "S_ll", "S_22", "S_l2")
N_R1: Final[int] = 2
SEC_PER_FRAME_EST: Final[float] = 115.0       # ~205 z=2 ROI windows x 0.515 s + coarse + CPU


def ws_path(p: Path) -> Path:
    return p if p.is_absolute() else WS / p


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------- plan
def plan_from_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    ids = [it["image_id"] for i, it in enumerate(items) if i % SUBSAMPLE == 0]
    half = (len(ids) + 1) // 2
    shards = [ids[:half], ids[half:]]
    core = {"tag": TAG, "subsample": SUBSAMPLE, "num_shards": NUM_SHARDS, "shards": shards}
    sha = hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()
    return {**core, "plan_sha256": sha, "n_frames": len(ids)}


def load_manifest() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    p = ws_path(MANIFEST)
    if sha256_file(p) != MANIFEST_SHA256:
        raise SystemExit("DEV-synth manifest sha256 != pin")
    raw = json.loads(p.read_text(encoding="utf-8"))
    return raw, raw["items"]


# --------------------------------------------------------------------------------------------------- per frame (CPU)
def pair_bin(s: np.ndarray) -> np.ndarray:
    k = np.floor((np.asarray(s, np.float64) - PAIR_SB_LO) / PAIR_SB_STEP).astype(np.int64) + 1
    return np.clip(k, 0, PAIR_N_SB + 1)


def frame_pairs(s_l: np.ndarray, s_2: np.ndarray, lbl: np.ndarray, road_c: np.ndarray, v_h_fallback: float
                ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Sparse moment cells of one frame + per-frame geometry / ROI diagnostics (pure numpy, label only for ``c``
    and the exactness mask ``label != 255``)."""
    h, w = lbl.shape
    if s_l.shape != (h, w) or s_2.shape != (h, w) or road_c.shape != (h, w):
        raise ValueError("shape mismatch")
    geom = T.fit_road_geometry(road_c.astype(bool))
    v_h = float(geom.v_h) if geom.ok else float(v_h_fallback)
    roi = VM.coarse_roi(road_c)
    roi_src = "coarse"
    if roi is None:
        roi, roi_src = VM.fallback_roi(h, w, v_h), "fallback"
    exact = lbl != LABEL_VOID
    sel = roi & exact
    if not (np.isfinite(s_l[sel]).all() and np.isfinite(s_2[sel]).all()):
        raise FloatingPointError("non-finite llr on selected pixels")
    lq_row = G.quantize_l(np.log(VM.tau_coarse(v_h, h)))
    rr, cc = np.nonzero(sel)
    sl = s_l[rr, cc].astype(np.float64)
    s2 = s_2[rr, cc].astype(np.float64)
    lq = lq_row[rr]
    kb = pair_bin(sl)
    cl = lbl[rr, cc].astype(np.int64)
    if cl.size and not np.isin(cl, (0, 1)).all():
        raise ValueError("labels inside the exact ROI must be 0 / 1")
    if cl.size:
        key = np.stack([lq, kb, cl], axis=1)
        uk, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        n = len(uk)
        cells = {"lq": uk[:, 0].astype(np.int32), "kb": uk[:, 1].astype(np.int16), "c": uk[:, 2].astype(np.int8),
                 "n": np.bincount(inv, minlength=n).astype(np.int64)}
        for name, val in (("S_l", sl), ("S_2", s2), ("S_ll", sl * sl), ("S_22", s2 * s2), ("S_l2", sl * s2)):
            cells[name] = np.bincount(inv, weights=val, minlength=n)
    else:
        cells = {"lq": np.zeros(0, np.int32), "kb": np.zeros(0, np.int16), "c": np.zeros(0, np.int8),
                 "n": np.zeros(0, np.int64), **{m: np.zeros(0) for m in MOMENTS[1:]}}
    obst = lbl == 1
    info = {"v_h_coarse": float(v_h), "v_h_coarse_ok": bool(geom.ok), "v_h_coarse_reason": geom.reason,
            "roi_src": roi_src, "n_roi": int(roi.sum()), "n_sel": int(sel.sum()),
            "n_roi_void": int((roi & ~exact).sum()), "n_road_px": int((lbl == 0).sum()), "n_obst_px": int(obst.sum()),
            "n_obst_in_roi": int((obst & roi).sum()), "n_cells": int(cells["n"].size),
            "pred_road_px": int(road_c.sum())}
    return cells, info


class PairAccumulator:
    def __init__(self) -> None:
        self.image_ids: list[str] = []
        self.parts: list[dict[str, np.ndarray]] = []

    def add(self, image_id: str, cells: dict[str, np.ndarray]) -> None:
        if image_id in self.image_ids:
            raise ValueError(f"{image_id} added twice")
        f = len(self.image_ids)
        self.parts.append({"frame": np.full(cells["n"].shape, f, np.int32), **cells})
        self.image_ids.append(image_id)

    def arrays(self) -> dict[str, np.ndarray]:
        keys = ("frame", "lq", "kb", "c", *MOMENTS)
        out = {k: (np.concatenate([p[k] for p in self.parts]) if self.parts else np.zeros(0)) for k in keys}
        out["image_ids"] = np.asarray(self.image_ids, dtype=np.str_)
        return out

    def save(self, path: Path, meta: dict[str, Any]) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = self.arrays()
        full = {**meta, "format": "roadobs.v01b_pairs/v1", "moments": list(MOMENTS), "L_Q": G.L_Q,
                "sb_lo_hi_step": [PAIR_SB_LO, PAIR_SB_HI, PAIR_SB_STEP]}
        h = hashlib.sha256(json.dumps(full, sort_keys=True).encode())
        for k in sorted(arrays):
            h.update(k.encode())
            h.update(np.ascontiguousarray(arrays[k]).tobytes())
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, meta_json=np.asarray(json.dumps(full, sort_keys=True)),
                            content_sha256=np.asarray(h.hexdigest()), **arrays)
        tmp.replace(path)
        return {"path": str(path.relative_to(WS)) if path.is_relative_to(WS) else str(path),
                "file_sha256": sha256_file(path), "content_sha256": h.hexdigest(),
                "n_frames": len(self.image_ids), "n_cells": int(arrays["n"].size)}


def load_pairs(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------------------------------- GPU worker
def coarse_pass(runner: Any, img: np.ndarray) -> tuple[Any, np.ndarray, int]:
    """Coarse ``z_low`` llr (native, torch) + road prediction (native bool, nearest read-back) in one replay."""
    import cv2
    import torch
    import torch.nn.functional as F

    from roadobs.inference.uem_dd import check_window_geometry
    from roadobs.method.zoom_oracle import _windowed_forward, rescale_image, zoom_hw

    h, w = img.shape[:2]
    img_l = rescale_image(img, Z_LOW)
    hl, wl = img_l.shape[:2]
    if (hl, wl) != zoom_hw(h, w, Z_LOW):
        raise RuntimeError("coarse rescale size")
    n_full = check_window_geometry(hl, wl, runner.window, runner.stride)
    with torch.inference_mode():
        x = runner.transform(image=img_l)["image"].unsqueeze(0).to(runner.device)
        llr_z, cov_z, n_fwd, sem = _windowed_forward(runner, x, (hl, wl), list(range(n_full)), need_sem=True)
        del x
        if not bool(cov_z.all()):
            raise RuntimeError("coarse exhaustive pass left zoomed pixels uncovered")
        fill = llr_z[cov_z].min()
        src = torch.where(cov_z, llr_z, fill)
        llr = F.interpolate(src[None, None], size=(h, w), mode="bilinear", align_corners=False, antialias=False)[0, 0]
        if not bool(torch.isfinite(llr).all()):
            raise FloatingPointError("coarse llr not finite")
    road_z = (sem.detach().cpu().numpy() == ROAD_TRAIN_ID).astype(np.uint8)
    road_c = cv2.resize(road_z, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return llr, road_c, n_fwd


def worker(args: argparse.Namespace) -> int:
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    sys.dont_write_bytecode = True
    import torch

    import g2_d1_oracle_resolution as D1
    import method_g_f1 as MF
    from eval_uem_dd import load_label
    from roadobs.inference.uem_dd import read_image_rgb
    from roadobs.method.zoom_oracle import zoom_score
    from roadobs.tracking import git_state

    git_sha, git_dirty = git_state(WS)
    raw, items = load_manifest()
    plan = plan_from_items(items)
    ids = plan["shards"][args.shard]
    by_id = {it["image_id"]: it for it in items}
    finfo, fprov = MF.load_frame_info()                      # H-tau1c v_h(z=1) + pinned label-free fallback
    v_h_fb = float(fprov["v_h_fallback_pred"])
    remap = raw.get("label_remap", {})
    runner = D1._load_runner()
    torch.cuda.reset_peak_memory_stats()
    pacc, racc = PairAccumulator(), RH.RowHistAccumulator()
    frames: list[dict[str, Any]] = []
    r1: list[dict[str, Any]] = []
    t_run = time.time()
    for n, iid in enumerate(ids, 1):
        it = by_id[iid]
        ip, lp = WS / it["image"], WS / it["label"]
        if sha256_file(ip) != it["sha256"] or sha256_file(lp) != it["label_sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {iid}")
        img = read_image_rgb(ip)
        lbl = load_label(lp, remap)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        llr_c, road_c, n_c = coarse_pass(runner, img)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        zs = zoom_score(runner, img, Z_FINE, roi_label=lbl)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if n <= N_R1:
            ref = zoom_score(runner, img, Z_LOW).llr
            r1.append({"image_id": iid, "equal": bool(torch.equal(ref, llr_c)),
                       "max_abs": float((ref - llr_c).abs().max())})
        s_l = llr_c.detach().float().cpu().numpy()
        s_2 = zs.llr.detach().float().cpu().numpy()
        if zs.n_filled_in_roi:
            raise RuntimeError(f"{iid}: z=2 ROI not exact")
        cells, info = frame_pairs(s_l, s_2, lbl, road_c, v_h_fb)
        n_neg, n_pos = int((lbl == 0).sum()), int((lbl == 1).sum())
        racc.add(iid, it["seq_id"], s_2, lbl, n_neg=n_neg, n_pos=n_pos)
        pacc.add(iid, cells)
        v1 = finfo[iid]
        rec = {"image_id": iid, "seq_id": it["seq_id"], "city": it["city"], **info,
               "v_h_z1": v1["v_h"], "v_h_z1_source": v1["v_h_source"],
               "v_h_absdiff": round(abs(info["v_h_coarse"] - v1["v_h"]), 3),
               "n_win_coarse": n_c, "n_win_z2": zs.n_windows, "n_win_z2_full": zs.n_windows_full,
               "lat_coarse_ms": round((t1 - t0) * 1e3, 1), "lat_z2_ms": round((t2 - t1) * 1e3, 1),
               "cpu_ms": round((time.perf_counter() - t2) * 1e3, 1)}
        frames.append(rec)
        print(f"[v01b shard {args.shard}] {n}/{len(ids)} {iid} win_z2={zs.n_windows} v_h={info['v_h_coarse']:.1f} "
              f"(z1 {v1['v_h']:.1f}) lat={(t2 - t0):.1f}s elapsed={(time.time() - t_run) / 60:.1f}min", flush=True)
    out_dir = ws_path(OUT_DIR) / TAG
    sfx = f"{args.shard:02d}of{NUM_SHARDS:02d}"
    meta = {"step": STEP, "tag": TAG, "plan_sha256": plan["plan_sha256"], "manifest_sha256": MANIFEST_SHA256,
            "shard_index": args.shard, "num_shards": NUM_SHARDS, "z_low": Z_LOW, "z_fine": Z_FINE,
            "worker_git_sha": git_sha, "worker_git_dirty": git_dirty, "v_h_fallback": v_h_fb}
    pinfo = pacc.save(out_dir / f"pairs-{sfx}.npz", meta)
    rinfo = racc.save(out_dir / f"row-hist-z2-{sfx}.npz", meta)
    rinfo["path"] = str(Path(rinfo["path"]).relative_to(WS))
    all_ok = bool(len(frames) == len(ids) and r1 and all(x["equal"] for x in r1))
    out = {**meta, "image_ids": ids, "frames": frames, "R1": r1, "pairs": pinfo, "row_hist_z2": rinfo,
           "code_sha256": sha256_file(Path(__file__)), "h_tau1c_prov": {k: v for k, v in fprov.items()
                                                                     if isinstance(v, (str, int, float, bool))},
           "vram_peak_alloc_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
           "vram_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30,
           "wall_s": round(time.time() - t_run, 1), "worker_queue_job": os.environ.get("ROADOBS_JOB_ID"),
           "provenance_runner": runner.provenance, "all_ok": all_ok}
    args.worker_out.parent.mkdir(parents=True, exist_ok=True)
    args.worker_out.write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"all_ok": all_ok, "R1": r1, "pairs": pinfo["file_sha256"], "wall_s": out["wall_s"]}), flush=True)
    return 0 if all_ok else 1


FORGE_CFG_KEYS: Final[tuple[str, ...]] = ("step", "tag", "plan_sha256", "manifest_sha256", "shard_index", "num_shards",
                                          "z_low", "z_fine", "worker_git_sha", "worker_git_dirty", "v_h_fallback",
                                          "code_sha256", "worker_queue_job")
# AMD-METHOD-V-01b-01 (iter #29): two logging-only fixes, found after both shards had finished 121/121 frames.
#  (a) ``manifest_sha256`` is a ForgeRun contract key (filled from the provenance): the worker's value is logged as
#      ``worker_manifest_sha256`` and asserted equal to the provenance before the run is opened.
#  (b) ``exp`` is an eval stage (summary must carry AP / FPR95 / ...), but the capture is blind by design (R3): it logs
#      as ``debug`` like every other METHOD fit / diagnostic run, and the clean-tree property ``exp`` gave is kept by
#      an explicit guard (upload tree and worker tree must both be clean).
FORGE_CFG_RENAME: Final[dict[str, str]] = {"manifest_sha256": "worker_manifest_sha256"}
FORGE_STAGE: Final[str] = "debug"


def forge_config(d: dict[str, Any]) -> dict[str, Any]:
    cfg = {FORGE_CFG_RENAME.get(k, k): d[k] for k in FORGE_CFG_KEYS}
    cfg.update({"pairs": d["pairs"], "row_hist_z2": d["row_hist_z2"], "R1": d["R1"],
                "logged": "integrity + geometry diagnostics only; no statistic of g_2 - g_c before V-01b-fit"})
    return cfg


def shard_metrics(d: dict[str, Any]) -> dict[str, float]:
    fr = d["frames"]
    diffs = np.array([f["v_h_absdiff"] for f in fr], float)
    obst = sum(f["n_obst_px"] for f in fr)
    return {"n_evaluated": len(fr), "n_expected": len(d["image_ids"]), "all_ok": float(d["all_ok"]),
            "R1_ok": float(all(x["equal"] for x in d["R1"])), "wall_s": d["wall_s"],
            "vram_peak_alloc_gib": d["vram_peak_alloc_gib"], "vram_peak_reserved_gib": d["vram_peak_reserved_gib"],
            "n_coarse_fit_fail": float(sum(not f["v_h_coarse_ok"] for f in fr)),
            "n_roi_fallback": float(sum(f["roi_src"] == "fallback" for f in fr)),
            "v_h_absdiff_p50": float(np.median(diffs)), "v_h_absdiff_p95": float(np.percentile(diffs, 95)),
            "v_h_absdiff_max": float(diffs.max()),
            "obst_px_in_roi_frac": float(sum(f["n_obst_in_roi"] for f in fr) / obst) if obst else float("nan"),
            "lat_z2_p50_s": float(np.median([f["lat_z2_ms"] for f in fr]) / 1e3),
            "lat_coarse_p50_s": float(np.median([f["lat_coarse_ms"] for f in fr]) / 1e3),
            "win_z2_mean": float(np.mean([f["n_win_z2"] for f in fr]))}


def forge_upload(d: dict[str, Any], prov: Any, *, task: str, agent: str, mode: str,
                 run_dir: Path | None = None) -> tuple[str | None, str | None]:
    from roadobs.tracking import ForgeRun

    if prov.git_dirty or d["worker_git_dirty"] is not False:
        raise RuntimeError(f"refusing upload: tree dirty (upload {prov.git_dirty}, worker {d['worker_git_dirty']})")
    if not (prov.manifest_sha256 == d["manifest_sha256"] == MANIFEST_SHA256):
        raise RuntimeError(f"manifest sha mismatch: provenance {prov.manifest_sha256} worker {d['manifest_sha256']}")
    metrics = shard_metrics(d)
    with ForgeRun(stage=FORGE_STAGE, task_id=task, agent=agent, split="DEV-synth-v1", prereg_id="METHOD",
                  provenance=prov, config=forge_config(d), mode=mode, run_dir=run_dir,  # type: ignore[arg-type]
                  tags=("method:voi", f"step:{STEP}", "capture")) as run:
        run.log_artifact_file(WS / d["pairs"]["path"], name=f"{task}-pairs", artifact_type="v01b-pairs")
        run.log_artifact_file(WS / d["row_hist_z2"]["path"], name=f"{task}-rowhist-z2", artifact_type="row-hist")
        run.finalize(n_evaluated=len(d["frames"]), n_manifest=len(d["image_ids"]),
                     metrics={k: v for k, v in metrics.items() if k not in ("n_evaluated", "n_expected")},
                     per_image=d["frames"], allow_nan_keys=("obst_px_in_roi_frac",))
        ids = (run.run_id, run.url)
    return ids


def shard(args: argparse.Namespace) -> int:
    import g2_d1_oracle_resolution as D1

    wj = ws_path(OUT_DIR) / TAG / f"worker-{args.shard:02d}of{NUM_SHARDS:02d}.json"
    if not args.upload_only:
        wj.unlink(missing_ok=True)
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--shard", str(args.shard),
               "--worker-out", str(wj)]
        rc = subprocess.run(cmd, cwd=str(WS)).returncode
        if not wj.exists():
            raise SystemExit(rc or 1)
    else:
        rc = 0
    d = json.loads(wj.read_text(encoding="utf-8"))
    for key in ("pairs", "row_hist_z2"):
        if sha256_file(WS / d[key]["path"]) != d[key]["file_sha256"]:
            raise RuntimeError(f"{key} file changed since the worker wrote it")
    metrics = shard_metrics(d)
    print(json.dumps(metrics), flush=True)
    rc = rc or (0 if d["all_ok"] and metrics["n_evaluated"] == metrics["n_expected"] else 1)
    if args.mode == "disabled":
        return rc
    task = f"METHOD-{STEP}-capture-{TAG}-shard{args.shard:02d}of{NUM_SHARDS:02d}"
    run_id, url = forge_upload(d, D1.provenance(MANIFEST), task=task, agent=args.agent, mode=args.mode)
    print(f"[{STEP}] Logged to Forge: run_id={run_id} url={url}", flush=True)
    return rc


# --------------------------------------------------------------------------------------------------- self-test
def _synthetic(seed: int, h: int = 1024, w: int = 2048, road: bool = True
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    v = np.arange(h, dtype=np.float64)[:, None]
    u = np.arange(w, dtype=np.float64)[None, :]
    half = np.maximum(0.0, 2.2 * (v - 430.0))
    road_m = (np.abs(u - w / 2) <= half) & (v > 430) if road else np.zeros((h, w), bool)
    lbl = np.full((h, w), LABEL_VOID, np.uint8)
    lbl[road_m] = 0
    lbl[600:640, 1000:1060] = 1                        # obstacle on the road
    lbl[900:910, :][road_m[900:910, :]] = LABEL_VOID   # void strip on the road (ego / unlabeled): in ROI, not exact
    road_pred = road_m.copy()
    road_pred[600:640, 1000:1060] = False              # segmentor cuts the obstacle (hole -> filled in the ROI)
    s_l = rng.normal(-8, 3, (h, w)).astype(np.float32)
    s_2 = (0.9 * s_l + rng.normal(0.5, 1.5, (h, w))).astype(np.float32)
    return s_l, s_2, lbl, road_pred


def self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    s_l, s_2, lbl, road = _synthetic(0)
    cells, fi = frame_pairs(s_l, s_2, lbl, road, 415.76)
    roi = VM.coarse_roi(road)
    sel = roi & (lbl != LABEL_VOID)
    checks["count_total"] = int(cells["n"].sum()) == int(sel.sum()) == fi["n_sel"]
    checks["obstacle_hole_in_roi"] = fi["n_obst_in_roi"] == fi["n_obst_px"] == 40 * 60
    checks["void_excluded"] = fi["n_roi_void"] == int((roi & (lbl == LABEL_VOID)).sum()) and fi["n_roi_void"] > 0
    checks["coarse_fit_ok"] = fi["v_h_coarse_ok"] and abs(fi["v_h_coarse"] - 430.0) < 3.0
    info["v_h_synth"] = fi["v_h_coarse"]
    # moments reproduce the exact variance of ANY affine combination per tau cell (obs: fit-agnostic capture)
    a2, b2, al, bl = 0.61, 3.7, 0.67, 3.94
    rr, cc = np.nonzero(sel)
    lq_px = G.quantize_l(np.log(VM.tau_coarse(fi["v_h_coarse"], 1024)))[rr]
    d = (a2 * s_2[rr, cc].astype(np.float64) + b2) - (al * s_l[rr, cc].astype(np.float64) + bl)
    errs = []
    for q in np.unique(cells["lq"])[::7]:
        m = cells["lq"] == q
        n = cells["n"][m].sum()
        e_l, e_2 = cells["S_l"][m].sum() / n, cells["S_2"][m].sum() / n
        v_l = cells["S_ll"][m].sum() / n - e_l ** 2
        v_2 = cells["S_22"][m].sum() / n - e_2 ** 2
        c_l2 = cells["S_l2"][m].sum() / n - e_l * e_2
        var_m = a2 * a2 * v_2 + al * al * v_l - 2 * a2 * al * c_l2
        mean_m = a2 * e_2 + b2 - al * e_l - bl
        dq = d[lq_px == q]
        errs.append(max(abs(var_m - dq.var()) / dq.var(), abs(mean_m - dq.mean())))
    info["moment_max_err"] = float(max(errs))
    checks["moments_exact_affine_combo"] = max(errs) < 1e-8 and len(errs) >= 3
    # the tau key is the coarse tau of the row
    checks["lq_matches_tau_coarse"] = set(np.unique(cells["lq"])) == set(np.unique(lq_px))
    # s_l bin conditioning: one cell's pixels lie inside the declared bin
    k0 = int(cells["kb"][np.argmax(cells["n"])])
    m0 = pair_bin(s_l[rr, cc]) == k0
    lo = PAIR_SB_LO + (k0 - 1) * PAIR_SB_STEP
    checks["sb_bin_bounds"] = bool(((s_l[rr, cc][m0] >= lo) & (s_l[rr, cc][m0] < lo + PAIR_SB_STEP)).all())
    checks["sb_under_over"] = list(pair_bin(np.array([-99.0, 99.0, -40.0, 31.99]))) == [0, PAIR_N_SB + 1, 1, PAIR_N_SB]
    # empty road prediction -> label-free fallback horizon + fallback ROI
    _, _, lbl0, road0 = _synthetic(1, road=False)
    lbl0[500:, :] = 0
    c0, f0 = frame_pairs(s_l, s_2, lbl0, road0, 415.76)
    checks["fallback_path"] = (not f0["v_h_coarse_ok"] and f0["v_h_coarse"] == 415.76 and f0["roi_src"] == "fallback"
                               and int(c0["n"].sum()) == int((lbl0 == 0).sum()))
    # non-finite on selected pixels is refused
    bad = s_2.copy()
    bad[700, 1024] = np.nan
    try:
        frame_pairs(s_l, bad, lbl, road, 415.76)
        checks["nan_refused"] = False
    except FloatingPointError:
        checks["nan_refused"] = True
    # accumulator round trip + determinism
    with tempfile.TemporaryDirectory() as td:
        acc = PairAccumulator()
        acc.add("a", cells)
        acc.add("b", c0)
        i1 = acc.save(Path(td) / "p.npz", {"x": 1})
        back = load_pairs(Path(td) / "p.npz")
        cells2, _ = frame_pairs(s_l, s_2, lbl, road, 415.76)
        acc2 = PairAccumulator()
        acc2.add("a", cells2)
        acc2.add("b", c0)
        i2 = acc2.save(Path(td) / "q.npz", {"x": 1})
        checks["roundtrip"] = (int(back["n"].sum()) == int(cells["n"].sum() + c0["n"].sum())
                               and list(back["image_ids"]) == ["a", "b"]
                               and int((back["frame"] == 1).sum()) == c0["n"].size)
        checks["deterministic_content"] = i1["content_sha256"] == i2["content_sha256"]
        try:
            acc.add("a", cells)
            checks["dup_refused"] = False
        except ValueError:
            checks["dup_refused"] = True
    # plan: deterministic 1-in-2 subsample, 2 disjoint covering shards (fake items; the real manifest in `plan`)
    items = [{"image_id": f"x{i:03d}"} for i in range(484)]
    p1, p2 = plan_from_items(items), plan_from_items(items)
    flat = p1["shards"][0] + p1["shards"][1]
    checks["plan"] = (p1["plan_sha256"] == p2["plan_sha256"] and p1["n_frames"] == 242 and len(set(flat)) == 242
                      and flat == [f"x{i:03d}" for i in range(0, 484, 2)] and len(p1["shards"][0]) == 121)
    # AMD-METHOD-V-01b-01: the full upload path (config -> ForgeRun -> artifacts -> finalize) runs end to end on a
    # real ForgeRun (wandb disabled, no network); both iter #28/#29 refusals are reproduced on the old settings.
    from roadobs.tracking import ContractError, ForgeRun, Provenance

    prov = Provenance(git_sha="0" * 40, git_dirty=False, ckpt_sha256="c" * 64, manifest_sha256=MANIFEST_SHA256,
                      eval_sha="e" * 64, hashes_verified=True)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "p.npz").write_bytes(b"pairs")
        (tdp / "r.npz").write_bytes(b"rows")
        fr = [{"image_id": f"f{i}", "v_h_absdiff": float(i), "n_obst_px": 10, "n_obst_in_roi": 9 + i,
               "v_h_coarse_ok": bool(i), "roi_src": "road", "lat_z2_ms": 1.0, "lat_coarse_ms": 0.5, "n_win_z2": 7}
              for i in range(2)]
        fake = {k: f"v_{k}" for k in FORGE_CFG_KEYS} | {
            "manifest_sha256": MANIFEST_SHA256, "worker_git_dirty": False, "frames": fr, "image_ids": ["f0", "f1"],
            "all_ok": True, "R1": [{"image_id": "f0", "equal": True, "max_abs": 0.0}], "wall_s": 1.0,
            "vram_peak_alloc_gib": 1.0, "vram_peak_reserved_gib": 2.0,
            "pairs": {"path": str(tdp / "p.npz")}, "row_hist_z2": {"path": str(tdp / "r.npz")}}

        def _upload(dd: dict[str, Any], pv: Any) -> str:
            try:
                forge_upload(dd, pv, task="selftest", agent="claude", mode="disabled", run_dir=tdp / "wb")
                return "ok"
            except ContractError:
                return "contract"
            except RuntimeError:
                return "guard"

        def _old(cfg: dict[str, Any], stage: str) -> str:
            try:
                with ForgeRun(stage=stage, task_id="selftest", agent="claude", split="DEV-synth-v1",  # type: ignore[arg-type]
                              prereg_id="METHOD", provenance=prov, config=cfg, mode="disabled", run_dir=tdp / "wb") as r:
                    m = shard_metrics(fake)
                    r.finalize(n_evaluated=2, n_manifest=2, per_image=fr,
                               metrics={k: v for k, v in m.items() if k not in ("n_evaluated", "n_expected")})
                return "ok"
            except ContractError:
                return "contract"

        cfg = forge_config(fake)
        checks["forge_upload_end_to_end"] = (_upload(fake, prov) == "ok" and "manifest_sha256" not in cfg
                                             and cfg["worker_manifest_sha256"] == MANIFEST_SHA256)
        checks["forge_old_cfg_refused"] = _old({k: fake[k] for k in FORGE_CFG_KEYS}, "debug") == "contract"
        checks["forge_old_stage_refused"] = (_old(cfg, "exp") == "contract" and _old(cfg, FORGE_STAGE) == "ok")
        checks["forge_guards"] = (_upload(fake | {"worker_git_dirty": True}, prov) == "guard"
                                  and _upload(fake | {"manifest_sha256": "x" * 64}, prov) == "guard"
                                  and _upload(fake, Provenance(**{**prov.as_config(), "git_dirty": True,
                                                                  "hash_problems": ()})) == "guard")
    return {"ok": all(checks.values()), "n_pass": sum(checks.values()), "n_checks": len(checks), "checks": checks,
            "info": info}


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
        r = self_test()
        print(json.dumps(r, indent=1))
        return 0 if r["ok"] else 1
    if args.cmd == "plan":
        _raw, items = load_manifest()
        pl = plan_from_items(items)
        cities = {it["image_id"]: it["city"] for it in items}
        print(json.dumps({"plan_sha256": pl["plan_sha256"], "n_frames": pl["n_frames"],
                          "shards": [{"n": len(s), "est_hours": round(len(s) * SEC_PER_FRAME_EST / 3600, 2),
                                      "cities": {c: sum(cities[i] == c for i in s) for c in sorted(set(cities.values()))}}
                                     for s in pl["shards"]]}, indent=1))
        return 0
    if args.cmd == "worker":
        return worker(args)
    return shard(args)


if __name__ == "__main__":
    raise SystemExit(main())
