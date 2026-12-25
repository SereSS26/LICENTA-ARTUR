#!/usr/bin/env python3
"""GATE Coverage@K (PREREG_V2 §2.4, deadline 2026-12-31): can multi-source SAM 2.1 proposals recover the small
obstacles UEM misses?

Run inside ``.venv-flowclas`` through ``scripts/gpu_queue_runner.py`` (single GPU process). Pre-registered in
``configs/method/v2_confirm_registry.json`` (entry ``GATE-COV-LaF229``) before any number exists.

Per frame (LaF-229 = DEV-real, CONFIRM tier, diagnostic: consumes no LaF config slot; zero fitting):
1. Proposal sources, all SAM 2.1 Hiera-L (same checkpoint as F-official):
   * ``amg``      - official ``sam2`` pip ``SAM2AutomaticMaskGenerator`` with FlowCLAS's settings (32x32 grid,
                    pred_iou 0.8, stability 0.95, box-NMS 0.7). NOTE: FlowCLAS's own AMG copy
                    (``core/.../sam2/automatic_mask_generator.py:248-297``) scales the grid by the 1024x1024 resized
                    input but normalises by the original (h, w), so on a 2048-wide LaF frame its prompts only cover
                    x <= 1024/2048 = left half (see ``--self-test``); this gate uses the correctly-mapped pip AMG.
   * ``uem``      - point prompts at the top-32 local maxima (r=16 px greedy suppression) of UEM ``llr`` inside the
                    hole-filled UEM road ``R`` (E05's reference); multimask (3 masks / prompt).
   * ``flowclas`` - same on FlowCLAS ``neg_log_p`` (unbounded; ``score_raw`` saturates at 1 in fp16).
   * ``fisher``   - same on the E05 Fisher score (0 parameters).
2. Ranking (0 parameters): mean E05 Fisher score inside the mask over the FULL frame; greedy full-frame mask-IoU NMS
   0.7 in rank order (audit #59: no annotation/ROI dependence before selection; ROI used only for GT IoU).
3. GT components = the frozen evaluator's instancer (8-connected ``label == 1``, instances < thresh_instsize voided,
   ``comp_idx`` = ascending instance id inside the ROI); areas are asserted equal to the pinned D0 parent.
4. Coverage@K = share of GT comps with a top-K proposal at IoU >= 0.5 (primary; 0.25 secondary), K in {16, 32, 64}
   plus ``all``; per area bin, for the 92 UEM zero-overlap comps, and per source (each ranked alone).
Gate: Coverage@32 (IoU >= 0.5, 50-256 px, all sources) < 50 % -> Tiny RGB Obstacle Detector goes to P0.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

SPLIT = "LaF-train-G2-stride5-229"
KS = (16, 32, 64)
IOU_THRS = (0.5, 0.25)
SOURCES = ("amg", "uem", "flowclas", "fisher")
N_PEAKS, PEAK_R = 32, 16
NMS_IOU = 0.7
GATE_K, GATE_IOU, GATE_THR = 32, 0.5, 0.50
AMG_CFG = {"points_per_side": 32, "points_per_batch": 64, "pred_iou_thresh": 0.8, "stability_score_thresh": 0.95,
           "box_nms_thresh": 0.7, "crop_n_layers": 0, "min_mask_region_area": 0, "multimask_output": True}
SAM_CFG_YAML = "configs/sam2.1/sam2.1_hiera_l.yaml"
SAM_CKPT = "checkpoints/flowclas/sam2.1_hiera_large.pt"
BINS = ("50_256", "256_1024")


def coverage_config() -> dict[str, Any]:
    """Registered (hashed) configuration of the gate: method + pinned inputs (reuses E05's cache pins)."""
    from diag_v2_01 import D0_PARENT_SHA256, e05_config

    e05 = e05_config(SPLIT)
    return {"diagnostic": "GATE-COVERAGE@K", "prereg": "PREREG_V2 §2.4", "split": SPLIT,
            "manifest_sha256": e05["manifest_sha256"], "uem_cache": e05["uem_cache"],
            "flowclas_cache": e05["flowclas_cache"], "d0_parent_sha256": D0_PARENT_SHA256,
            "sam": {"config": SAM_CFG_YAML, "ckpt_sha256": "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318",
                    "package": "sam2 (pip, official)", "amg": AMG_CFG},
            "sources": {"amg": "SAM2AutomaticMaskGenerator grid", "uem": "llr peaks in R",
                        "flowclas": "neg_log_p peaks in R", "fisher": "E05 Fisher peaks in R"},
            "peaks": {"n": N_PEAKS, "suppress_radius_px": PEAK_R, "region": "E05 road reference R",
                      "multimask_output": True},
            "ranking": "mean E05 Fisher score inside mask (full frame, annotation-free)", "nms_mask_iou": NMS_IOU,
            "nms_domain": "full frame", "gt_iou_domain": "frozen-evaluator ROI", "revision": "audit59-no-roi-before-selection",
            "K": list(KS), "iou_thresholds": list(IOU_THRS),
            "gate": {"K": GATE_K, "iou": GATE_IOU, "bin": "50_256", "threshold": GATE_THR,
                     "rule": "coverage < threshold -> Tiny RGB detector P0 (Week 2), else P1"}}


# ---------------------------------------------------------------------------------------------- pure helpers
def gt_components(label: np.ndarray, thresh_instsize: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Frozen-evaluator GT instances (``default_instancer`` + ``segment_metrics`` order) -> (flat ROI index arrays, roi)."""
    from scipy.ndimage import label as cc_label

    inst, n = cc_label(label == 1, structure=np.ones((3, 3), dtype=np.uint8))
    lab = label.copy()
    counts = np.bincount(inst.ravel(), minlength=n + 1)
    for comp in np.flatnonzero(counts < thresh_instsize):
        lab[inst == comp] = 255
    roi = lab < 255
    ids = np.unique(inst[roi & (inst > 0)])
    return [np.flatnonzero(((inst == i) & roi).ravel()) for i in ids], roi


def top_peaks(score: np.ndarray, region: np.ndarray, n: int = N_PEAKS, r: int = PEAK_R) -> np.ndarray:
    """Greedy top-``n`` maxima inside ``region`` with Chebyshev suppression radius ``r``. Returns (k, 2) (x, y)."""
    from scipy.ndimage import maximum_filter

    s = np.where(region, score.astype(np.float32), -np.inf)
    cand = np.flatnonzero(((s == maximum_filter(s, size=2 * r + 1, mode="constant", cval=-np.inf)) & region).ravel())
    if cand.size == 0:
        return np.zeros((0, 2), np.float32)
    cand = cand[np.argsort(-s.ravel()[cand], kind="stable")][:20000]
    ys, xs = np.divmod(cand, s.shape[1])
    keep: list[int] = []
    for i in range(cand.size):
        if all(abs(int(ys[i]) - int(ys[j])) > r or abs(int(xs[i]) - int(xs[j])) > r for j in keep):
            keep.append(i)
            if len(keep) == n:
                break
    return np.stack([xs[keep], ys[keep]], axis=1).astype(np.float32)


def rank_and_nms(scores: np.ndarray, iou_mat: np.ndarray, thr: float = NMS_IOU) -> list[int]:
    order = np.argsort(-scores, kind="stable")
    kept: list[int] = []
    for i in order:
        if not kept or bool((iou_mat[i, kept] <= thr).all()):
            kept.append(int(i))
    return kept


def first_hit_rank(gt_iou: np.ndarray, ranked: list[int], thr: float) -> int:
    """1-based rank of the first ranked proposal reaching IoU >= thr with this GT comp (0 = never)."""
    for r, i in enumerate(ranked, 1):
        if gt_iou[i] >= thr:
            return r
    return 0


def frame_stats(masks: Any, roi_idx: Any, fisher_flat: Any, gts: list[np.ndarray],
                chunk: int = 1 << 18) -> dict[str, Any]:
    """masks: (N, HW) bool torch tensor. Audit #59 fix: ranking (mean Fisher) and the NMS mask-IoU use the FULL frame,
    so nothing before selection depends on the annotation (the GT-derived ROI / void mask). Only the evaluation
    (IoU with the GT comps) is on ROI pixels, as in the frozen evaluator (fp32: counts exact < 2^24)."""
    import torch

    n, hw = masks.shape
    area_full = torch.zeros(n, dtype=torch.float32, device=masks.device)
    ssum = torch.zeros(n, dtype=torch.float32, device=masks.device)
    inter = torch.zeros((n, n), dtype=torch.float32, device=masks.device)
    ff = fisher_flat.float()
    for a in range(0, hw, chunk):  # pixel chunks bound VRAM (full frame ~2x the ROI); per-chunk fp32 counts exact
        mf = masks[:, a:a + chunk].float()
        area_full += mf.sum(1)
        ssum += mf @ ff[a:a + chunk]
        inter += mf @ mf.T
        del mf
    score = ssum / area_full.clamp(min=1.0)
    iou = inter / (area_full[:, None] + area_full[None, :] - inter).clamp(min=1.0)
    score = torch.where(area_full > 0, score, torch.full_like(score, -1e9))
    del inter
    m = masks[:, roi_idx].float()  # evaluation only
    pos = torch.full((masks.shape[1],), -1, dtype=torch.long, device=m.device)
    pos[roi_idx] = torch.arange(roi_idx.numel(), device=m.device)
    area = m.sum(1)
    g_iou = torch.zeros((m.shape[0], len(gts)), dtype=torch.float32, device=m.device)
    for j, g in enumerate(gts):
        gi = pos[torch.as_tensor(g, device=m.device, dtype=torch.long)]
        if bool((gi < 0).any()):
            raise ValueError("GT component pixel outside the ROI")
        it = m[:, gi].sum(1)
        g_iou[:, j] = it / (area + float(g.size) - it).clamp(min=1.0)
    return {"score": score.cpu().numpy(), "iou": iou.cpu().numpy(), "g_iou": g_iou.cpu().numpy(),
            "area": area_full.cpu().numpy(), "area_roi": area.cpu().numpy()}


def coverage_table(comp_rows: list[dict[str, Any]], key: str, k: int | None, pop: Any) -> float:
    rows = [r for r in comp_rows if pop(r)]
    if not rows:
        return float("nan")
    return float(np.mean([(r[key] > 0) and (k is None or r[key] <= k) for r in rows]))


def summarize(comp_rows: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    pops = {"bin50_256": lambda r: r["area_bin"] == "50_256", "bin256_1024": lambda r: r["area_bin"] == "256_1024",
            "c92": lambda r: r["in_d0_zero92"], "c92_bin50_256": lambda r: r["in_d0_zero92"] and r["area_bin"] == "50_256"}
    for src in ("all", *SOURCES):
        for thr in IOU_THRS:
            key = f"rank_{src}_iou{int(thr * 100)}"
            for pname, pop in pops.items():
                for k in (*KS, None):
                    out[f"cov_{src}_iou{int(thr * 100)}_at{k or 'all'}_{pname}"] = coverage_table(comp_rows, key, k, pop)
    for pname, pop in pops.items():
        out[f"n_comp_{pname}"] = float(sum(1 for r in comp_rows if pop(r)))
    return out


# ---------------------------------------------------------------------------------------------- GPU worker
def _worker(args: argparse.Namespace) -> int:
    os.environ["WANDB_MODE"] = "disabled"
    sys.dont_write_bytecode = True
    import torch

    import smiyc_wrapper as sw
    from diag_v2_01 import D0_PARENT, D0_PARENT_SHA256, SMALL_BINS, fisher_score, road_reference, sha256_file
    from roadobs.cache_io import load_cache_meta, npz_sha_verified_count, read_cached_frame
    from roadobs.governance import require_registered
    from roadobs.inference.uem_dd import read_image_rgb
    from roadobs.offline import blocked_attempts, install_network_guard
    from roadobs.profiling import apply_vram_budget
    from roadobs.tracking import git_state

    cfg = coverage_config()
    gov = require_registered(SPLIT, cfg)
    git_sha, git_dirty = git_state(WS)
    man_p = WS / "manifests/laf_train_g2_stride5_229.json"
    # audit #74 corr. 4: ONE read, SHA of the parsed bytes == the registered config's manifest_sha256
    from roadobs.manifest_io import load_label_verified, read_manifest_verified

    raw, _entries, _man_sha = read_manifest_verified(man_p, cfg["manifest_sha256"])
    items = raw["items"][: args.limit] if args.limit else raw["items"]
    if sha256_file(WS / D0_PARENT) != D0_PARENT_SHA256:
        raise SystemExit("D0 parent sha mismatch")
    d0 = json.loads((WS / D0_PARENT).read_text(encoding="utf-8"))
    d0c = {(c["image_id"], c["comp_idx"]): c for c in d0["per_component"]}
    caches = {}
    for name in ("uem_cache", "flowclas_cache"):
        pin = cfg[name]
        _, recs = load_cache_meta(WS / pin["dir"], expected_cache_key=pin["cache_key"], expected_git_sha=pin["git_sha"],
                                  expected_frames_sha256=pin["frames_jsonl_sha256"])
        caches[name] = (WS / pin["dir"], recs)
    instsize = sw.SEG_CONFIGS["obstacle"]["thresh_instsize"]

    if sha256_file(WS / SAM_CKPT) != cfg["sam"]["ckpt_sha256"]:
        raise SystemExit("SAM 2.1 checkpoint sha mismatch")
    install_network_guard()
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    dev = torch.device("cuda")
    vram_frac = apply_vram_budget(dev)
    sam = build_sam2(SAM_CFG_YAML, str(WS / SAM_CKPT), device=dev)
    sam.eval()
    amg = SAM2AutomaticMaskGenerator(sam, output_mode="binary_mask", **AMG_CFG)
    pred = SAM2ImagePredictor(sam)

    comp_rows: list[dict[str, Any]] = []
    img_rows: list[dict[str, Any]] = []
    lat_ms: list[float] = []
    peak_alloc = peak_reserved = 0.0
    t_start = time.time()
    for idx, it in enumerate(items, 1):
        iid = it["image_id"]
        ip = WS / it["image"]
        if sha256_file(ip) != it["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on {iid}")
        img = read_image_rgb(ip)
        lbl = load_label_verified(it, raw.get("label_remap", {}), WS)  # decoded from the SHA-verified bytes
        h, w = lbl.shape
        fu = read_cached_frame(caches["uem_cache"][0], caches["uem_cache"][1][iid])
        ff = read_cached_frame(caches["flowclas_cache"][0], caches["flowclas_cache"][1][iid])
        ref, _ = road_reference(fu["sem_argmax"])
        fis = fisher_score([fu["llr"].astype(np.float32), ff["score_raw"].astype(np.float32)], ref)
        gts, roi = gt_components(lbl, instsize)
        for j, g in enumerate(gts):  # GT identity == frozen evaluator (D0 parent)
            if d0c[(iid, j)]["area_px"] != g.size:
                raise RuntimeError(f"GT comp mismatch {iid}#{j}: {g.size} vs {d0c[(iid, j)]['area_px']}")
        if (iid, len(gts)) in d0c:
            raise RuntimeError(f"{iid}: D0 has more GT comps than the re-derived instancer")

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.inference_mode():  # fp32 like F-official (no autocast)
            anns = amg.generate(img)
            pred.set_image(img)
            src_masks: dict[str, list[Any]] = {"amg": [torch.as_tensor(a["segmentation"], device=dev).reshape(-1)
                                                       for a in anns]}
            for src, smap in (("uem", fu["llr"]), ("flowclas", ff["neg_log_p"]), ("fisher", fis)):
                pts = top_peaks(smap, ref)
                src_masks[src] = []
                if len(pts):  # batched single-point prompts (B, 1, 2) in original-image (x, y) pixels
                    _, uc, lb, _ = pred._prep_prompts(pts[:, None, :], np.ones((len(pts), 1)), None, None,
                                                      normalize_coords=True)
                    mk, _, _ = pred._predict(uc, lb, None, None, multimask_output=True, return_logits=False)
                    src_masks[src] = list(mk.reshape(-1, h * w).bool())
        torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_alloc = max(peak_alloc, float(torch.cuda.max_memory_allocated()))
        peak_reserved = max(peak_reserved, float(torch.cuda.max_memory_reserved()))

        all_m = [m for s in SOURCES for m in src_masks[s]]
        src_of = [s for s in SOURCES for _ in src_masks[s]]
        roi_t = torch.as_tensor(np.flatnonzero(roi.reshape(-1)), device=dev, dtype=torch.long)
        fis_t = torch.as_tensor(fis.reshape(-1), device=dev)
        st = frame_stats(torch.stack(all_m).bool(), roi_t, fis_t, gts) if all_m else None
        ranked = {"all": rank_and_nms(st["score"], st["iou"]) if st else []}
        for s in SOURCES:
            sel = [i for i, x in enumerate(src_of) if x == s]
            if st and sel:
                sub = rank_and_nms(st["score"][sel], st["iou"][np.ix_(sel, sel)])
                ranked[s] = [sel[i] for i in sub]
            else:
                ranked[s] = []
        for j, g in enumerate(gts):
            c = d0c[(iid, j)]
            if c["area_bin"] not in SMALL_BINS:
                continue
            row = {"image_id": iid, "seq_id": it["seq_id"], "comp_idx": j, "area_px": int(g.size),
                   "area_bin": c["area_bin"], "in_d0_zero92": bool(c["sIoU"] == 0.0), "uem_sIoU": float(c["sIoU"]),
                   "best_iou_any": float(st["g_iou"][:, j].max()) if st else 0.0}
            for src, rk in ranked.items():
                for thr in IOU_THRS:
                    row[f"rank_{src}_iou{int(thr * 100)}"] = first_hit_rank(st["g_iou"][:, j], rk, thr) if st else 0
            comp_rows.append(row)
        img_rows.append({"image_id": iid, "seq_id": it["seq_id"], "n_gt_comp": len(gts),
                         **{f"n_prop_{s}": len(src_masks[s]) for s in SOURCES}, "n_prop_after_nms": len(ranked["all"]),
                         "lat_ms": round(lat_ms[-1], 1)})
        del src_masks, all_m, st
        torch.cuda.empty_cache()
        if True:  # every frame: the DEC-009 driver logs live/frames_done from this line
            print(f"[coverage] {idx}/{len(items)} {iid} props={img_rows[-1]['n_prop_after_nms']} "
                  f"lat={lat_ms[-1] / 1000:.1f}s elapsed={(time.time() - t_start) / 60:.1f}min", flush=True)

    summ = summarize(comp_rows)
    n92_ok = args.limit is not None or summ["n_comp_c92"] == 92
    gate_val = summ[f"cov_all_iou{int(GATE_IOU * 100)}_at{GATE_K}_bin50_256"]
    lat = np.asarray(lat_ms)
    out = {"split": SPLIT, "config": cfg, "governance": gov, "git_sha": git_sha, "git_dirty": git_dirty,
           "queue_job": os.environ.get("ROADOBS_JOB_ID"), "n_evaluated": len(items), "n_manifest": len(raw["items"]),
           "limit": args.limit, "metrics": summ, "n_npz_sha_verified_at_read": npz_sha_verified_count(),
           "gate": {"coverage_at32_iou50_bin50_256": gate_val, "threshold": GATE_THR,
                    "decision": ("TINY_RGB_P0" if gate_val < GATE_THR else "TINY_RGB_P1") if args.limit is None else "n/a (limit)"},
           "lat_p50_ms": float(np.percentile(lat, 50)), "lat_p95_ms": float(np.percentile(lat, 95)),
           "vram_peak_alloc_gib": peak_alloc / 2**30, "vram_peak_reserved_gib": peak_reserved / 2**30,
           "vram_fraction": vram_frac, "network_attempts_blocked": blocked_attempts(), "wall_s": time.time() - t_start,
           "sam_precision": {"dtype": str(next(sam.parameters()).dtype).replace("torch.", ""),
                             "autocast": "none", "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                             "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32)},
           "per_image": img_rows, "per_component": comp_rows}
    args.worker_out.parent.mkdir(parents=True, exist_ok=True)
    args.worker_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    if not n92_ok:  # JSON kept for inspection; the upload is refused by the non-zero exit
        raise RuntimeError(f"expected the 92 UEM zero-overlap comps, got {summ['n_comp_c92']}")
    print(json.dumps({"gate": out["gate"], **{k: round(v, 4) for k, v in summ.items()
                      if "_at32_" in k and "iou50" in k}}, indent=1), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------- Forge upload
def sam_precision_desc(data: dict[str, Any]) -> str:
    """Actual SAM 2.1 numerics (audit #60 corr. 3: was mis-declared as bf16 autocast). Runs recorded since iter #61
    carry ``sam_precision``; older JSONs ran the same code path (``torch.inference_mode``, no autocast, fp32 weights),
    with torch-default TF32 flags (matmul off, cuDNN conv on) that were not recorded."""
    sp = data.get("sam_precision")
    if sp:
        return (f"{sp['dtype']} weights, autocast={sp['autocast']}, matmul_tf32={sp['matmul_allow_tf32']}, "
                f"cudnn_tf32={sp['cudnn_allow_tf32']}")
    return "fp32 weights, no autocast (torch-default TF32 flags, not recorded by this pre-#61 run)"


def coverage_provenance() -> Any:
    from diag_v2_01 import flowclas_ckpts, uem_ckpts
    from roadobs.tracking import collect_provenance

    return collect_provenance(ckpt_paths={**uem_ckpts(), **flowclas_ckpts(with_sam=True)},
                              manifest_path=WS / "manifests/laf_train_g2_stride5_229.json")


def _upload(data: dict[str, Any], args: argparse.Namespace, out_json: Path, live_run: Any = None,
            prov: Any = None, session: dict[str, float] | None = None) -> str | None:
    """``live_run`` = the ForgeRun opened before the GPU worker (DEC-009, stats_pid=worker.pid); without it this is
    the ``--upload-only`` re-upload of a saved JSON (no live telemetry, recorded as such in the config)."""
    from diag_v2_01 import _wait_clean_tree
    from roadobs.governance import tier_tags
    from roadobs.tracking import REQUIRED_EVAL_SUMMARY_KEYS, ForgeRun

    if live_run is None and args.stage == "exp" and args.mode != "disabled":
        _wait_clean_tree(args.clean_wait_min)
    metrics = {k: float("nan") for k in REQUIRED_EVAL_SUMMARY_KEYS}  # pixel/segment metrics: not applicable
    metrics.update({k: data[k] for k in ("lat_p50_ms", "lat_p95_ms", "vram_peak_alloc_gib", "vram_peak_reserved_gib")})
    metrics.update(data["metrics"])
    metrics["gate_coverage_at32_iou50_bin50_256"] = data["gate"]["coverage_at32_iou50_bin50_256"]
    metrics["gate_tiny_rgb_p0"] = float(data["gate"]["decision"] == "TINY_RGB_P0")
    metrics["n_npz_sha_verified_at_read"] = float(data.get("n_npz_sha_verified_at_read", float("nan")))  # audit #68
    sess = session or {}
    for k in ("forge_init_s", "forge_session_s", "session_minus_worker_s"):
        metrics[k] = float(sess.get(k, float("nan")))
    allow_nan = {k for k, v in metrics.items() if isinstance(v, float) and math.isnan(v)}
    prov = prov if prov is not None else coverage_provenance()
    from roadobs.tracking import verify_worker_manifest_sha  # audit #62 corr. 2 (also on --upload-only)
    verify_worker_manifest_sha(data["config"].get("manifest_sha256"), WS / "manifests/laf_train_g2_stride5_229.json",
                               prov)
    reserved = set(prov.as_config()) | {"split"}
    cfg = {(f"cfg_{k}" if k in reserved else k): v for k, v in data["config"].items()}
    cfg.update({"worker_git_sha": data["git_sha"], "worker_git_dirty": data["git_dirty"], "queue_job": data["queue_job"],
                "governance": data["governance"], "summary_eval_keys": "NaN: proposal-coverage diagnostic, not a scorer",
                "sam_precision": sam_precision_desc(data),
                "latency_scope": f"SAM 2.1 proposals (AMG + 96 point prompts) per frame, {sam_precision_desc(data)}, "
                                 "GPU sync"})
    # audit #60 corr. 3: a --limit subset is never reported as a complete evaluation
    subset = bool(data["limit"]) or data["n_evaluated"] != data["n_manifest"]
    if subset and args.stage == "exp":
        raise SystemExit(f"coverage: subset ({data['n_evaluated']}/{data['n_manifest']} frames, limit={data['limit']}) "
                         "cannot be uploaded as stage=exp; rerun on the full manifest or use --stage smoke")
    n = data["n_evaluated"] if subset else data["n_manifest"]  # smoke subset: counts over the evaluated prefix only
    if subset:
        cfg.update({"eval_scope": f"SUBSET {data['n_evaluated']}/{data['n_manifest']} (limit={data['limit']}): "
                                  "NOT a complete evaluation", "n_manifest_full": data["n_manifest"]})
    else:
        cfg["eval_scope"] = "complete"
    cfg["forge_session"] = ("live for the whole GPU worker (DEC-009, stats_pid=worker.pid, 5 s sampling)"
                            if live_run is not None else "upload-only re-upload of a saved JSON (no live telemetry)")
    tags = ("group:V2-04-sam-proposals", "gate:coverage@K", *tier_tags(data["split"]),
            *(("subset", "incomplete-eval") if subset else ()))

    def fin(run: Any) -> str | None:
        run.log_artifact_file(out_json, name=f"{args.task_id}-json", artifact_type="diagnostic")
        run.finalize(n_evaluated=data["n_evaluated"], n_manifest=n, metrics=metrics, per_image=data["per_image"],
                     per_component=data["per_component"] or None, allow_nan_keys=allow_nan)
        print(f"[coverage] Forge ({args.mode}): run_id={run.run_id} url={run.url}", flush=True)
        return run.run_id

    if live_run is not None:
        try:
            live_run.run.config.update(cfg, allow_val_change=True)
            live_run.run.tags = tuple(dict.fromkeys((*(live_run.run.tags or ()), *tags)))
        except Exception as exc:  # noqa: BLE001 - disabled mode; summary + tables still carry the result
            print(f"[coverage] live config update skipped: {exc}", flush=True)
        return fin(live_run)
    with ForgeRun(stage=args.stage, task_id=args.task_id, agent="claude", split=data["split"], prereg_id="PREREG_V2",
                  provenance=prov, config=cfg, mode=args.mode, tags=tags) as run:
        return fin(run)


PROG_RE = re.compile(r"\[coverage\] (\d+)/(\d+) \S+ props=(\d+) lat=([0-9.]+)s")


def drive_live(args: argparse.Namespace, out_json: Path, cmd: list[str], prov: Any = None) -> str | None:
    """DEC-009 (audit #65 corr. 5): ForgeRun opened before the SAM worker, kept live until finalize, System
    telemetry sampled on the worker pid; the worker blocks on stdin until the run is initialised ('go')."""
    from roadobs.governance import tier_tags
    from roadobs.tracking import ForgeRun, verify_worker_manifest_sha

    if args.limit and args.stage == "exp":  # refuse before any GPU work (the upload would refuse anyway)
        raise SystemExit("coverage: --limit subset cannot run as stage=exp; use --stage smoke")
    prov = prov if prov is not None else coverage_provenance()
    reserved = set(prov.as_config()) | {"split"}  # ForgeRun contract keys (same mapping as _upload)
    out_json.unlink(missing_ok=True)
    t_proc = time.time()
    proc = subprocess.Popen(cmd, cwd=str(WS), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        with ForgeRun(stage=args.stage, task_id=args.task_id, agent="claude", split=SPLIT, prereg_id="PREREG_V2",
                      provenance=prov, config={**{(f"cfg_{k}" if k in reserved else k): v
                                                  for k, v in coverage_config().items()}, "live_init": True},
                      mode=args.mode, tags=("group:V2-04-sam-proposals", "forge:live", *tier_tags(SPLIT)),
                      stats_pid=proc.pid, stats_sampling_interval=5.0) as run:
            forge_init_s = time.time() - t_proc
            t_session = time.time()
            assert proc.stdin is not None
            try:
                proc.stdin.write("go\n")
                proc.stdin.flush()
                proc.stdin.close()
            except BrokenPipeError:
                pass
            print(f"[coverage] ForgeRun initialised in {forge_init_s:.1f} s; worker released ('go')", flush=True)
            if args.mode != "disabled":
                try:
                    run.run.define_metric("live/frames_done")
                    run.run.define_metric("live/*", step_metric="live/frames_done")
                except Exception:  # noqa: BLE001
                    pass
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                m = PROG_RE.search(line)
                if m:
                    i, n_tot = int(m.group(1)), int(m.group(2))
                    run.log({"live/frames_done": i, "live/progress_pct": round(100.0 * i / max(n_tot, 1), 2),
                             "live/props_after_nms": int(m.group(3)), "live/last_lat_s": float(m.group(4))})
            rc = proc.wait()
            if rc != 0 or not out_json.exists():
                raise RuntimeError(f"coverage worker exited with code {rc} (no result JSON)")
            data = json.loads(out_json.read_text(encoding="utf-8"))
            verify_worker_manifest_sha(data["config"].get("manifest_sha256"),
                                       WS / "manifests/laf_train_g2_stride5_229.json", prov)
            session_s = time.time() - t_session
            ww = data.get("wall_s")
            sess = {"forge_init_s": forge_init_s, "forge_session_s": session_s,
                    "session_minus_worker_s": session_s - float(ww) if isinstance(ww, (int, float)) else float("nan")}
            return _upload(data, args, out_json, live_run=run, prov=prov, session=sess)
    finally:
        if proc.poll() is None:
            proc.kill()


# ---------------------------------------------------------------------------------------------- self-test (CPU)
def _self_test() -> int:
    import tempfile

    import torch

    ok: dict[str, bool] = {}
    # 1) FlowCLAS AMG-copy coordinate bug (arithmetic of automatic_mask_generator.py:248-249 + transforms.py:60-67)
    grid = np.array([[0.0, 0.0], [1.0, 1.0]])  # (x, y) normalised grid corners
    for (h, w), x_max in (((1024, 2048), 0.5), ((720, 1280), 0.8)):
        pts = grid * np.array([1024, 1024])[None, ::-1]          # points_scale = img_size(1024,1024)[::-1]
        norm = pts / np.array([w, h])[None, :]                   # transform_coords(normalize, orig_hw=(h, w))
        ok[f"flowclas_amg_grid_x_max_{w}"] = abs(norm[1, 0] - x_max) < 1e-9
    # 2) GT instancing == frozen evaluator (incl. small-instance voiding) on a toy label
    lab = np.zeros((20, 30), np.uint8); lab[0, :] = 255
    lab[2:6, 2:6] = 1; lab[10:13, 10:13] = 1; lab[15, 20] = 1   # 16 px, 9 px (voided), 1 px (voided)
    gts, roi = gt_components(lab, 10)
    ok["gt_instancer"] = len(gts) == 1 and gts[0].size == 16 and not roi[11, 11] and not roi[0, 0]
    # 3) peaks: greedy suppression + region restriction
    s = np.zeros((50, 60), np.float32); s[10, 10] = 5; s[12, 12] = 4; s[40, 50] = 3; s[45, 5] = 9
    reg = np.ones_like(s, bool); reg[45, 5] = False
    p = top_peaks(s, reg, n=5, r=4)
    ok["peaks"] = p.tolist()[:2] == [[10.0, 10.0], [50.0, 40.0]] and len(p) >= 2
    # 4) coverage ranks through frame_stats + NMS (CPU torch)
    H, W = 20, 30
    m = torch.zeros((3, H * W), dtype=torch.bool)
    g = np.flatnonzero((np.arange(H * W).reshape(H, W) % W < 5).ravel())  # left 5 columns
    m[0, g] = True                       # exact GT
    m[1, g] = True                       # duplicate -> suppressed
    m[2, :] = True                       # whole image
    fis = torch.zeros(H * W); fis[g] = 10.0
    st = frame_stats(m, torch.arange(H * W), fis, [g])
    rk = rank_and_nms(st["score"], st["iou"])
    ok["nms_dedup"] = rk == [0, 2]
    ok["first_hit"] = first_hit_rank(st["g_iou"][:, 0], rk, 0.5) == 1
    # audit #59: ranking + NMS must not change when the annotation ROI changes (only g_iou may)
    m2 = torch.zeros((2, H * W), dtype=torch.bool)
    m2[0, :] = True; m2[1, g] = True  # whole-frame vs GT-sized mask; Fisher high only outside a shrunken ROI
    fis2 = torch.zeros(H * W); fis2[g] = 1.0; fis2[np.arange(H * W) % W >= 25] = 50.0
    roi_small = torch.as_tensor(np.flatnonzero(np.arange(H * W) % W < 10))
    sa, sb = frame_stats(m2, torch.arange(H * W), fis2, [g]), frame_stats(m2, roi_small, fis2, [g])
    sc = frame_stats(m2, roi_small, fis2, [g], chunk=7)
    ok["chunked_equal"] = all(np.allclose(sc[k], sb[k], rtol=0, atol=1e-6) for k in ("score", "iou", "g_iou"))
    ok["ranking_roi_independent"] = (np.array_equal(sa["score"], sb["score"]) and np.array_equal(sa["iou"], sb["iou"])
                                     and rank_and_nms(sa["score"], sa["iou"]) == rank_and_nms(sb["score"], sb["iou"]))
    rows = [{"area_bin": "50_256", "in_d0_zero92": True, "rank_all_iou50": 1},
            {"area_bin": "50_256", "in_d0_zero92": False, "rank_all_iou50": 40},
            {"area_bin": "256_1024", "in_d0_zero92": True, "rank_all_iou50": 0}]
    ok["coverage_table"] = (coverage_table(rows, "rank_all_iou50", 32, lambda r: r["area_bin"] == "50_256") == 0.5
                            and coverage_table(rows, "rank_all_iou50", None, lambda r: True) == 2 / 3)
    # 5) Forge stage=exp contract path (mode=disabled; git_state patched clean)
    import roadobs.tracking as tr
    orig = tr.git_state
    tr.git_state = lambda repo=WS: ("f" * 40, False)  # noqa: E731
    try:
        with tempfile.TemporaryDirectory() as td:
            oj = Path(td) / "o.json"; oj.write_text("{}", encoding="utf-8")
            comp = [dict(r, image_id="a", seq_id="s", comp_idx=0, area_px=60, uem_sIoU=0.0, best_iou_any=0.9,
                         **{f"rank_{s}_iou{t}": 1 for s in ("all", *SOURCES) for t in (50, 25)}) for r in rows]
            import hashlib
            _msha = hashlib.sha256((WS / "manifests/laf_train_g2_stride5_229.json").read_bytes()).hexdigest()
            data = {"split": SPLIT, "config": {"split": SPLIT, "manifest_sha256": _msha}, "governance": {},
                    "git_sha": "f" * 40, "git_dirty": False, "queue_job": "t", "n_evaluated": 2, "n_manifest": 2,
                    "limit": None, "metrics": summarize(comp), "gate": {"coverage_at32_iou50_bin50_256": 1.0, "decision": "n/a"},
                    "lat_p50_ms": 1.0, "lat_p95_ms": 2.0, "vram_peak_alloc_gib": 1.0, "vram_peak_reserved_gib": 1.5,
                    "per_image": [{"image_id": "a"}, {"image_id": "b"}], "per_component": comp}
            ns = argparse.Namespace(stage="exp", mode="disabled", task_id="COV-selftest", clean_wait_min=0.0,
                                    limit=None)
            from diag_v2_01 import uem_ckpts as _u  # noqa: F401  (import check only)
            import diag_v2_01 as dv
            ou, of = dv.uem_ckpts, dv.flowclas_ckpts
            ck = Path(td) / "c.ckpt"; ck.write_bytes(b"x")
            dv.uem_ckpts = lambda: {"u": ck}  # noqa: E731
            dv.flowclas_ckpts = lambda with_sam: {"f": ck}  # noqa: E731
            try:
                _upload(data, ns, oj)
                ok["forge_exp_contract"] = True
                sub = dict(data, n_manifest=229, limit=2)
                try:
                    _upload(sub, ns, oj)
                    ok["subset_exp_refused"] = False
                except SystemExit:
                    ok["subset_exp_refused"] = True
                _upload(sub, argparse.Namespace(stage="smoke", mode="disabled", task_id="COV-selftest-subset",
                                                clean_wait_min=0.0), oj)
                ok["subset_smoke_tagged"] = True
                try:  # audit #62 corr. 2: a worker JSON whose manifest SHA differs is never uploaded
                    _upload(dict(data, config=dict(data["config"], manifest_sha256="0" * 64)), ns, oj)
                    ok["upload_sha_mismatch_refused"] = False
                except Exception as exc:  # noqa: BLE001
                    ok["upload_sha_mismatch_refused"] = type(exc).__name__ == "ContractError"
                ok["precision_not_bf16"] = "bf16" not in sam_precision_desc(data) and "fp32" in sam_precision_desc(data)
                # audit #65 corr. 5: live driver - ForgeRun before the worker, stats_pid, 'go', per-frame progress
                live = dict(data, wall_s=0.1)
                src = Path(td) / "src.json"; src.write_text(json.dumps(live), encoding="utf-8")
                wj = Path(td) / "w.json"
                stub = Path(td) / "stub.py"
                stub.write_text("import sys\nassert sys.stdin.readline().strip() == 'go', 'started before Forge'\n"
                                "for i in range(1, 4): print(f'[coverage] {i}/3 img{i} props=12 lat=2.5s elapsed=0.1min')\n"
                                f"open({str(wj)!r}, 'w').write(open({str(src)!r}).read())\n", encoding="utf-8")
                logged: list[dict[str, Any]] = []
                fins: list[dict[str, Any]] = []
                inits: list[str] = []
                o_log, o_fin, o_init = tr.ForgeRun.log, tr.ForgeRun.finalize, tr.ForgeRun.__init__
                tr.ForgeRun.log = lambda self, m, step=None: logged.append(dict(m))  # type: ignore[method-assign]

                def spy_fin(self: Any, **kw: Any) -> None:
                    fins.append({"pid": self.stats_pid, "iv": self.stats_sampling_interval,
                                 "init": kw["metrics"]["forge_init_s"], "sess": kw["metrics"]["forge_session_s"]})
                    return o_fin(self, **kw)

                def spy_init(self: Any, *a: Any, **kw: Any) -> None:
                    inits.append(kw["task_id"])
                    o_init(self, *a, **kw)

                tr.ForgeRun.finalize, tr.ForgeRun.__init__ = spy_fin, spy_init  # type: ignore[method-assign]
                try:
                    rid = drive_live(ns, wj, [sys.executable, str(stub)])
                finally:
                    tr.ForgeRun.log, tr.ForgeRun.finalize, tr.ForgeRun.__init__ = o_log, o_fin, o_init  # type: ignore
                ok["live_progress"] = [r["live/frames_done"] for r in logged] == [1, 2, 3]
                ok["live_one_run_stats_pid"] = (inits == ["COV-selftest"] and len(fins) == 1
                                                and fins[0]["pid"] is not None and fins[0]["iv"] == 5.0
                                                and fins[0]["init"] >= 0 and fins[0]["sess"] > 0 and rid is not None)
                try:  # a --limit subset is refused before the worker starts
                    drive_live(argparse.Namespace(**{**vars(ns), "limit": 2}), wj, [sys.executable, "-c", "1/0"])
                    ok["live_subset_exp_refused"] = False
                except SystemExit:
                    ok["live_subset_exp_refused"] = True
            finally:
                dv.uem_ckpts, dv.flowclas_ckpts = ou, of
    finally:
        tr.git_state = orig
    # 6) GT instancing reproduces the pinned D0 parent component areas on real LaF labels (first 5 frames)
    from diag_v2_01 import D0_PARENT
    from eval_uem_dd import load_label
    d0 = json.loads((WS / D0_PARENT).read_text(encoding="utf-8"))
    by = {}
    for c in d0["per_component"]:
        by.setdefault(c["image_id"], []).append(c["area_px"])
    raw = json.loads((WS / "manifests/laf_train_g2_stride5_229.json").read_text(encoding="utf-8"))
    good = True
    for it in raw["items"][:5]:
        gg, _ = gt_components(load_label(WS / it["label"], raw.get("label_remap", {})), 10)
        good &= [x.size for x in gg] == by.get(it["image_id"], [])
    ok["gt_matches_d0_first5"] = bool(good)
    ok = {k: bool(v) for k, v in ok.items()}
    allok = all(ok.values())
    print(json.dumps({"coverage_at_k_self_test": "PASS" if allok else "FAIL", **ok}))
    return 0 if allok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--print-config-hash", action="store_true")
    ap.add_argument("--task-id", default="V2-04-coverage-at-k-laf229")
    ap.add_argument("--out-json", type=Path, default=Path("results/v2/coverage_at_k_laf229.json"))
    ap.add_argument("--limit", type=int, default=None, help="smoke only (decision reported as n/a)")
    ap.add_argument("--stage", default="exp", choices=("smoke", "debug", "exp"))
    ap.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    ap.add_argument("--clean-wait-min", type=float, default=90.0)
    ap.add_argument("--worker-out", type=Path, default=None)
    ap.add_argument("--upload-only", action="store_true")
    ap.add_argument("--wait-go", action="store_true", help="(internal) worker: block on stdin 'go' from the driver")
    args = ap.parse_args()
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    if args.self_test:
        return _self_test()
    if args.print_config_hash:
        from roadobs.governance import config_sha256
        c = coverage_config()
        print(json.dumps({"config": c, "config_sha256": config_sha256(c)}, indent=2))
        return 0
    if args.worker_out is not None:
        if args.wait_go:  # audit #65 corr. 5: no GPU work before the driver's ForgeRun is initialised
            go = sys.stdin.readline().strip()
            if go != "go":
                raise SystemExit(f"worker: driver did not send 'go' (got {go!r}); no GPU work done")
        return _worker(args)
    out_json = args.out_json if args.out_json.is_absolute() else WS / args.out_json
    if not args.upload_only:
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker-out", str(out_json), "--wait-go"]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        drive_live(args, out_json, cmd)  # DEC-009: live for the whole GPU execution
        return 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    _upload(data, args, out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
