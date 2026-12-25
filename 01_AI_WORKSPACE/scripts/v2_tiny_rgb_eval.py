#!/usr/bin/env python3
"""V2-S2 P0 · Official Frozen SMIYC Evaluator + FP16 Cache Writer for Tiny RGB Obstacle Detector.

Implements ``AMD-V2-S2-TINY-01 §(a)-(b)`` for EXPLORE evaluation on ``DEV-synth-v1`` (``in-generator``) and
real-obstacle ``RA-classic-60`` (max 3 pre-committed versions, mandatory ``N1`` pass gate, paired 2,000-replicate
sequence-block bootstrap vs ``E05`` and ``UEM`` via frozen ``eval/smiyc_wrapper.py``).

Anti-reward-hacking & provenance invariants:
* Explicit split allowlist ``{"DEV-synth-v1", "RA-classic-60"}`` + ``governance.check_manifest_identity``
  (refuses any CONFIRM / SELECT / FINAL / LaF / SMIYC / HOLDOUT / SOS split).
* On ``RA-classic-60``: refuses unless (1) a verified ``N1`` null-control JSON for the exact ``ckpt_sha256`` has
  ``verdict == "PASS"`` (``n1 <= 10%`` and ``n1 <= 0.25 * coco``) AND (2) ``(ckpt_sha256, config_sha256)`` is
  pre-registered in ``configs/method/tiny_rgb_ra60_versions.json`` (cap ``<= 3`` versions total).
* Single-read SHA-verified checkpoint, manifest (``roadobs.manifest_io.read_manifest_verified``), and labels
  (``roadobs.manifest_io.load_label_verified``); script SHA verified at import.
* Compressed FP16 score cache via ``roadobs.cache_io.ScoreCacheWriter`` (SHA-keyed with full ``git_sha``).
* Live DEC-009 CoreWeave Forge run (``stats_pid=os.getpid()``, 5 s sampling, ``wandb.Image`` panels, GFLOPs/frame).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[1]
for _p in (WS / "src", WS / "eval", WS / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_SHA256_AT_IMPORT = hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest()

ALLOWED_SPLITS: dict[str, dict[str, Any]] = {
    "DEV-synth-v1": {
        "manifest": "manifests/dev_synth_v1.json",
        "track": "obstacle",
        "in_generator": True,
        "uem_cache": "cache/score_maps/DEV-synth-v1/uem_dd_z1_tf32_wb9_naive",
        "flowclas_cache": "cache/score_maps/DEV-synth-v1/flowclas_raw",
        "e05_ref_json": None,
    },
    "RA-classic-60": {
        "manifest": "manifests/road_anomaly_60.json",
        "track": "anomaly",
        "in_generator": False,
        "uem_cache": "cache/score_maps/RA-classic-60/uem_dd_z1_fp32",
        "flowclas_cache": "cache/score_maps/RA-classic-60/flowclas_official_sam",
        "e05_ref_json": "results/v2/e05_fisher_ra60.json",
    },
}
RA60_VERSIONS_FILE = WS / "configs" / "method" / "tiny_rgb_ra60_versions.json"
RA60_MAX_VERSIONS = 3
N_BOOT = 2000
BOOT_SEED = 0
BOOT_STATS = ("AP", "FPR95", "f1_mean", "fp_per_frame", "recall_bin_50_256", "recall_bin_256_1024")
CONTRACT_KEYS = {"stage", "task_id", "agent", "split", "prereg_id", "seed", "queue_job_id", "python", "wandb_version"}
RESULT_DIR = WS / "results" / "v2" / "tiny_rgb"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git_head_clean() -> tuple[str, bool]:
    sha = subprocess.run(["git", "-C", str(WS), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    st = subprocess.run(["git", "-C", str(WS), "status", "--porcelain", "--untracked-files=all", "--", "."],
                        capture_output=True, text=True, check=True).stdout
    return sha, not st.strip()


def canonical_eval_config(split: str, ckpt_sha256: str, manifest_sha256: str, *, amp_bf16: bool,
                          score_mode: str = "logit") -> dict[str, Any]:
    spec = ALLOWED_SPLITS[split]
    return {
        "schema": "roadobs.tiny_rgb_eval_cfg/v1",
        "amd": "AMD-V2-S2-TINY-01",
        "model": "TinyRGBDetector",
        "split": split,
        "manifest": spec["manifest"],
        "manifest_sha256": manifest_sha256,
        "track": spec["track"],
        "ckpt_sha256": ckpt_sha256,
        "amp_bf16": bool(amp_bf16),
        "score_mode": score_mode,
        "cast_fp16": True,
    }


def config_sha256(cfg: dict[str, Any]) -> str:
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# Audit #78 corr. 5: registry, cap, positive control, train_cfg and null-control checks live in ONE shared module
# (src/roadobs/ra60_budget.py), also used by the H1 / H2 evaluators. The names below are thin delegations.
from roadobs import ra60_budget as _rb  # noqa: E402

requires_n3 = _rb.requires_n3
require_train_cfg = _rb.require_train_cfg


def verify_null_control_pass(null_json: Path, expected_ckpt_sha: str, *, require_n3: bool = False) -> dict[str, Any]:
    """AMD-V2-S2-TINY-01 §(c) via ``ra60_budget``; the returned dict keeps the parsed ``doc`` for the registry check."""
    return _rb.verify_null_control_pass(null_json, expected_ckpt_sha, require_n3=require_n3)


def verify_ra60_version_registered(ckpt_sha: str, cfg_sha: str, versions_path: Path = RA60_VERSIONS_FILE,
                                   gate_doc: dict[str, Any] | None = None, **pc_kw: Any) -> dict[str, Any]:
    """Audit #78 corr. 1/2: version == position, pinned v1/v2, positive control for EVERY unconsumed entry."""
    return _rb.verify_registry_entry(ckpt_sha, cfg_sha, gate_doc, versions_path, **pc_kw)


def eval_cached_baselines(split: str, raw_man: dict[str, Any], entries: list[Any], labels: list[np.ndarray]) -> dict[str, Any]:
    """Re-evaluate UEM and E05 Fisher from verified FP16 caches on the exact same manifest entries for paired bootstrap."""
    import smiyc_wrapper as sw
    from roadobs import cache_io
    from diag_v2_01 import fisher_score, road_reference

    spec = ALLOWED_SPLITS[split]
    uem_dir = WS / spec["uem_cache"]
    fc_dir = WS / spec["flowclas_cache"]
    if not (uem_dir.is_dir() and fc_dir.is_dir()):
        return {}

    _, uem_recs = cache_io.load_cache_meta(uem_dir)
    _, fc_recs = cache_io.load_cache_meta(fc_dir)
    track = spec["track"]
    ev_uem = sw.SMIYCEvaluator(entries, sw.EvalConfig(track=track, cast_fp16=True))
    ev_e05 = sw.SMIYCEvaluator(entries, sw.EvalConfig(track=track, cast_fp16=True))
    n_npz_before = cache_io.npz_sha_verified_count()
    for (entry, _it), lbl in zip(zip(entries, raw_man["items"], strict=True), labels, strict=True):
        u_arr = cache_io.read_cached_frame(uem_dir, uem_recs[entry.image_id])
        f_arr = cache_io.read_cached_frame(fc_dir, fc_recs[entry.image_id])
        u_llr = u_arr["llr"].astype(np.float32)
        f_raw = f_arr["score_raw"].astype(np.float32)
        ref_mask, _ = road_reference(u_arr["sem_argmax"])
        e05_s = fisher_score([u_llr, f_raw], ref_mask)
        ev_uem.add(entry.image_id, u_llr, lbl)
        ev_e05.add(entry.image_id, e05_s, lbl)
    res_uem = ev_uem.finalize()
    res_e05 = ev_e05.finalize()
    n_npz_read = cache_io.npz_sha_verified_count() - n_npz_before

    # Check exact fidelity against committed E05 reference JSON on RA-60 if present
    fid = None
    if spec["e05_ref_json"] and (WS / spec["e05_ref_json"]).is_file():
        ref = json.loads((WS / spec["e05_ref_json"]).read_text(encoding="utf-8"))["metrics"]
        diffs = {k: abs(float(res_e05.metrics[k]) - float(ref[k]))
                 for k in ("AP", "FPR95", "f1_mean", "fp_per_frame", "recall_bin_50_256")
                 if k in ref and math.isfinite(float(ref[k]))}
        max_d = max(diffs.values()) if diffs else 0.0
        fid = {"ref_json": spec["e05_ref_json"], "max_abs_diff": max_d, "diffs": diffs}
        if max_d > 1e-6:
            raise RuntimeError(f"E05 cache fidelity drift vs {spec['e05_ref_json']}: {diffs}")
    return {"uem": res_uem, "e05": res_e05, "n_npz_verified": n_npz_read, "e05_fidelity": fid}


def paired_comparisons(res_tiny: Any, baselines: dict[str, Any], n_boot: int = N_BOOT) -> tuple[dict[str, Any], dict[str, Any]]:
    import smiyc_wrapper as sw

    comp: dict[str, Any] = {}
    for bname in ("e05", "uem"):
        if bname not in baselines:
            continue
        bres = baselines[bname]
        rows: dict[str, Any] = {}
        for st in BOOT_STATS:
            try:
                b = sw.paired_block_bootstrap(bres, res_tiny, st, n_boot=n_boot, seed=BOOT_SEED)
                rows[st] = {
                    "baseline": float(bres.metrics[st]),
                    "tiny_rgb": float(res_tiny.metrics[st]),
                    "delta": float(b.delta),
                    "lo": float(b.ci_low),
                    "hi": float(b.ci_high),
                    "p_delta_le_0": float(b.p_delta_le_0),
                    "n_valid": int(b.n_valid),
                    "n_sequences": int(b.n_sequences),
                }
            except Exception as exc:  # noqa: BLE001
                rows[st] = {"error": str(exc)[:200]}
        comp[f"tiny_minus_{bname}"] = rows

    # PREREG_V2 §4 kill-gate vs E05
    kg: dict[str, Any] = {"evaluated": False}
    if "tiny_minus_e05" in comp:
        e = comp["tiny_minus_e05"]
        if all(isinstance(e.get(k), dict) and "delta" in e[k] for k in ("AP", "f1_mean", "fp_per_frame", "recall_bin_50_256")):
            pass_f1 = (e["f1_mean"]["delta"] >= 0.015) and (e["f1_mean"]["lo"] > 0.0)
            pass_r50 = (e["recall_bin_50_256"]["delta"] >= 0.030) and (e["recall_bin_50_256"]["lo"] > 0.0)
            guard_ap = e["AP"]["delta"] >= -0.010
            guard_fp = e["fp_per_frame"]["delta"] <= 0.10
            kg = {
                "evaluated": True,
                "pass_f1_ge_1_5pp_ci_gt_0": bool(pass_f1),
                "pass_r50_ge_3_0pp_ci_gt_0": bool(pass_r50),
                "guard_ap_ge_neg_1_0pp": bool(guard_ap),
                "guard_fp_le_pos_0_10": bool(guard_fp),
                "kill_gate_pass": bool((pass_f1 or pass_r50) and guard_ap and guard_fp),
            }
    return comp, kg


def measure_gflops(model: Any, x: Any, amp_bf16: bool) -> tuple[float, str | None]:
    import torch
    try:
        from torch.utils.flop_counter import FlopCounterMode
        fc = FlopCounterMode(display=False)
        with torch.no_grad(), torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=amp_bf16 and x.device.type == "cuda"), fc:
            _ = model(x)
        return float(fc.get_total_flops()) / 1e9, None
    except Exception as exc:  # noqa: BLE001
        return float("nan"), f"{type(exc).__name__}: {str(exc)[:300]}"


def make_panel(rgb: np.ndarray, lbl: np.ndarray, logit: np.ndarray, thresh: float) -> np.ndarray:
    step = 2 if rgb.shape[1] >= 1600 else 1
    r2 = rgb[::step, ::step].astype(np.float32)
    l2 = lbl[::step, ::step]
    s2 = logit[::step, ::step].astype(np.float32)
    ov = r2.copy()
    ov[l2 == 255] *= 0.4
    ov[l2 == 1] = 0.35 * ov[l2 == 1] + 0.65 * np.array([255, 0, 0], np.float32)
    pred = (s2 >= thresh) & (l2 != 255)
    ov[pred] = 0.4 * ov[pred] + 0.6 * np.array([0, 240, 255], np.float32)
    prob = 1.0 / (1.0 + np.exp(-np.clip(s2, -20.0, 20.0)))
    heat = np.repeat((prob * 255.0)[..., None], 3, axis=2)
    return np.concatenate([r2, ov, heat], axis=1).clip(0, 255).astype(np.uint8)


def evaluate(split: str, ckpt_path: Path, *, task_id: str, agent: str, mode: str,
             null_control_json: Path | None = None, save_cache: bool = False,
             cache_tag: str | None = None, amp_bf16: bool = True, n_boot: int = N_BOOT,
             allow_dirty: bool = False, run_dir: Path | None = None,
             result_dir: Path = RESULT_DIR, cache_root: Path | None = None,
             device_name: str | None = None, ra60_versions_path: Path = RA60_VERSIONS_FILE,
             run_baselines: bool = True, limit: int | None = None) -> dict[str, Any]:
    import torch
    from PIL import Image
    import smiyc_wrapper as sw
    from roadobs import cache_io, governance, manifest_io
    from roadobs.tiny_rgb import TinyRGBDetector, n_params
    from roadobs.tracking import ForgeRun, collect_provenance

    if split not in ALLOWED_SPLITS:
        raise ValueError(f"split {split!r} not in EXPLORE allowlist {sorted(ALLOWED_SPLITS)}; CONFIRM/FINAL refused")
    if sha256_file(SCRIPT_PATH) != SCRIPT_SHA256_AT_IMPORT:
        raise RuntimeError("v2_tiny_rgb_eval.py changed on disk after import")
    head, clean = git_head_clean()
    if not clean and not allow_dirty:
        raise SystemExit("v2_tiny_rgb_eval: git tree not clean (commit before submitting)")
    # audit #78 corr. 5: --allow-dirty on a budgeted split only as self-test (Forge disabled + temporary registry)
    _rb.guard_budgeted_dirty(split, allow_dirty=allow_dirty, mode=mode, registry_path=ra60_versions_path)

    spec = ALLOWED_SPLITS[split]
    man_p = WS / spec["manifest"]
    gov_id = governance.check_manifest_identity(man_p, split=split)
    if gov_id.get("manifest_tier") != "EXPLORE" or not gov_id.get("manifest_registered"):
        raise ValueError(f"refused non-EXPLORE or unregistered manifest: {gov_id}")

    ckpt_path = Path(ckpt_path)
    ckpt_bytes = ckpt_path.read_bytes()
    ckpt_sha = sha256_bytes(ckpt_bytes)

    prov = collect_provenance(ckpt_paths={"tiny_rgb": ckpt_path}, manifest_path=man_p)
    if not prov.hashes_verified:
        raise SystemExit(f"v2_tiny_rgb_eval: verify_hashes failed: {list(prov.hash_problems)}")
    raw_man, entries, man_sha = manifest_io.read_manifest_verified(man_p, expected_sha256=prov.manifest_sha256)
    if gov_id.get("manifest_sha256") != man_sha:
        raise ValueError("manifest SHA concordance failed between governance and single-read bytes")
    if raw_man.get("split") != split:
        raise ValueError(f"manifest split {raw_man.get('split')!r} != {split!r}")
    if limit is not None:
        if not allow_dirty:
            raise ValueError("--limit is allowed only in self-test (--allow-dirty)")
        entries = entries[:limit]
        raw_man = {**raw_man, "items": raw_man["items"][:limit]}

    ev_cfg = canonical_eval_config(split, ckpt_sha, man_sha, amp_bf16=amp_bf16)
    ev_cfg_sha = config_sha256(ev_cfg)

    sd = torch.load(io.BytesIO(ckpt_bytes), map_location="cpu", weights_only=False)
    null_info: dict[str, Any] | None = None
    ra60_reg: dict[str, Any] | None = None
    if split == "RA-classic-60":
        if null_control_json is None:
            raise ValueError("AMD-V2-S2-TINY-01 §(c): --null-control-json is MANDATORY for RA-classic-60")
        null_info = verify_null_control_pass(null_control_json, ckpt_sha,
                                             require_n3=requires_n3(require_train_cfg(sd)))
        gate_doc = null_info.pop("doc")
        if Path(ra60_versions_path).resolve() == RA60_VERSIONS_FILE.resolve():
            # audit #79 corr. 1 / #80: phase 1 of the single entry point (online, clean, queue job, registry at
            # HEAD); the per-slot claim is phase 2, inside the live Forge run, right before the first label
            ra60_reg = _rb.open_budgeted_scoring(split, ckpt_sha=ckpt_sha, cfg_sha=ev_cfg_sha, mode=mode,
                                                 gate_doc=gate_doc)
        else:
            verify_ra60_version_registered(ckpt_sha, ev_cfg_sha, ra60_versions_path, gate_doc=gate_doc)
            raise ValueError("audit #79 corr. 1: a temporary RA-60 registry is verification-only (self-test); "
                             "scoring REFUSED")

    captured_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = TinyRGBDetector().to(device)
    model.load_state_dict(sd["state_dict"])
    model.eval()
    npar = n_params(model)

    remap = {str(k): int(v) for k, v in (raw_man.get("label_remap") or {}).items()}
    writer = None
    ckey = None
    if save_cache:
        if not cache_tag:
            raise ValueError("--cache-tag is required with --save-cache")
        ckey = cache_io.compute_cache_key(
            model_name="TinyRGBDetector",
            ckpt_sha256={"tiny_rgb": ckpt_sha},
            manifest_sha256=man_sha,
            preproc_spec={"amp_bf16": bool(amp_bf16), "score_mode": "logit"},
            runner_code_sha256=sha256_file(WS / "src/roadobs/tiny_rgb.py"),
            extra={"eval_script_sha256": SCRIPT_SHA256_AT_IMPORT},
            git_sha=head,
        )
        writer = cache_io.ScoreCacheWriter(
            split=split,
            tag=cache_tag,
            cache_key=ckey,
            manifest_path=spec["manifest"],
            meta={
                "model_name": "TinyRGBDetector",
                "ckpt_path": str(ckpt_path.relative_to(WS)) if ckpt_path.is_relative_to(WS) else str(ckpt_path),
                "ckpt_sha256": {"tiny_rgb": ckpt_sha},
                "manifest_sha256": man_sha,
                "preproc": {"amp_bf16": bool(amp_bf16), "score_mode": "logit"},
                "runner_code_sha256": sha256_file(WS / "src/roadobs/tiny_rgb.py"),
                "channels": ["logit"],
            },
            git_sha=head,
            git_dirty=not clean,
            cache_root=cache_root or cache_io.CACHE_ROOT,
        )

    job_id = os.environ.get("ROADOBS_JOB_ID", "manual")
    tag = f"{task_id}-{head[:7]}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    is_in_gen = bool(spec["in_generator"])
    reserved = set(prov.as_config()) | CONTRACT_KEYS
    extra = {
        **ev_cfg,
        "config_sha256": ev_cfg_sha,
        "worker_git_sha": head,
        "worker_git_clean": clean,
        "script_sha256": SCRIPT_SHA256_AT_IMPORT,
        "captured_utc": captured_utc,
        "ckpt_path": str(ckpt_path.relative_to(WS)) if ckpt_path.is_relative_to(WS) else str(ckpt_path),
        "ckpt_step": sd.get("step"),
        "ckpt_worker_git_sha": sd.get("worker_git_sha"),
        "n_params": npar,
        "result_label": "in-generator" if is_in_gen else "real-obstacles-explore",
        "generator_overlap": is_in_gen,
        "null_control": null_info,
        "ra60_version": ra60_reg,
        "cache_tag": cache_tag if save_cache else None,
        "cache_key": ckey,
        "device": str(device),
        "forge_session": "live for the whole evaluation process (DEC-009, stats_pid=os.getpid(), 5 s sampling)",
    }
    user_cfg = {(f"cfg_{k}" if k in reserved else k): v for k, v in extra.items()}
    tags = (
        "group:V2-06-tiny-detector",
        "forge:live",
        "amd:AMD-V2-S2-TINY-01",
        "tier:EXPLORE",
        "in-generator" if is_in_gen else "real-obstacles",
        *(("ra60-kill-gate",) if split == "RA-classic-60" else ()),
    )

    stage = "debug" if allow_dirty else "exp"
    with ForgeRun(
        stage=stage, task_id=task_id, agent=agent, split=split, prereg_id="PREREG_V2",  # type: ignore[arg-type]
        provenance=prov, seed=BOOT_SEED, config=user_cfg, tags=tags, mode=mode,  # type: ignore[arg-type]
        run_dir=run_dir, stats_pid=os.getpid(), stats_sampling_interval=5.0,
    ) as frun:
        import wandb

        ev = sw.SMIYCEvaluator(entries, sw.EvalConfig(track=spec["track"], cast_fp16=True))
        labels: list[np.ndarray] = []
        lat_ms: list[float] = []
        panel_buf: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        gflops, gflops_err = float("nan"), None
        t_start = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        # audit #80 P2-1/P2-2: per-slot O_EXCL claim bound to this online run; labels only via the claim's loader
        bclaim = _rb.claim_budgeted_slot(ra60_reg, frun) if ra60_reg is not None else None
        load_label = (bclaim.label_loader(manifest_io.load_label_verified) if bclaim is not None
                      else manifest_io.load_label_verified)
        with torch.no_grad(), (bclaim if bclaim is not None else contextlib.nullcontext()):
            for idx, (entry, item) in enumerate(manifest_io.iter_entries_items(raw_man, entries)):
                img_p = WS / item["image"]
                img_bytes = img_p.read_bytes()
                if item.get("image_sha256") and sha256_bytes(img_bytes) != item["image_sha256"]:
                    raise ValueError(f"image sha mismatch on {entry.image_id}")
                rgb = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"))
                lbl = load_label(item, remap, WS)
                labels.append(lbl)
                x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0).to(device)
                if idx == 0:
                    gflops, gflops_err = measure_gflops(model, x, amp_bf16)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_bf16 and device.type == "cuda"):
                    lg = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1e3
                lat_ms.append(dt_ms)
                score = lg[0, 0].float().cpu().numpy()
                if not bool(np.isfinite(score).all()):
                    raise FloatingPointError(f"non-finite TinyRGB logits on {entry.image_id}")
                ev.add(entry.image_id, score, lbl)
                if writer is not None:
                    writer.write_frame(entry.image_id, {"logit": score.astype(np.float16)})
                if len(panel_buf) < 6 and bool((lbl == 1).any()):
                    panel_buf.append((entry.image_id, rgb, lbl, score.astype(np.float16)))
                if (idx + 1) % 20 == 0 or (idx + 1) == len(entries):
                    frun.log({"live/frames_done": idx + 1, "live/lat_ms": dt_ms}, step=idx + 1)

        wall_s = time.time() - t_start
        cache_meta_path = str(writer.finalize().relative_to(WS)) if writer is not None and cache_root is None else (
            str(writer.finalize()) if writer is not None else None
        )
        res = ev.finalize()
        metrics = dict(res.metrics)
        metrics["lat_p50_ms"] = float(np.percentile(lat_ms, 50))
        metrics["lat_p95_ms"] = float(np.percentile(lat_ms, 95))
        metrics["wall_s"] = float(wall_s)
        metrics["gflops_per_frame"] = float(gflops)
        metrics["vram_peak_alloc_gib"] = (torch.cuda.max_memory_allocated() / 2**30) if device.type == "cuda" else 0.0
        metrics["vram_peak_reserved_gib"] = (torch.cuda.max_memory_reserved() / 2**30) if device.type == "cuda" else 0.0
        metrics["generator_overlap"] = 1.0 if is_in_gen else 0.0

        baselines: dict[str, Any] = {}
        comp: dict[str, Any] = {}
        kg: dict[str, Any] = {"evaluated": False}
        if run_baselines and limit is None:
            baselines = eval_cached_baselines(split, raw_man, entries, labels)
            comp, kg = paired_comparisons(res, baselines, n_boot=n_boot)
            for cname, rows in comp.items():
                for st, info in rows.items():
                    if isinstance(info, dict) and "delta" in info:
                        metrics[f"{cname}_{st}_delta"] = info["delta"]
                        metrics[f"{cname}_{st}_lo"] = info["lo"]
                        metrics[f"{cname}_{st}_hi"] = info["hi"]
            if kg.get("evaluated"):
                metrics["kill_gate_vs_e05_pass"] = 1.0 if kg["kill_gate_pass"] else 0.0
            if "n_npz_verified" in baselines:
                metrics["n_npz_sha_verified_at_read"] = float(baselines["n_npz_verified"])

        allow_nan = [k for k, v in metrics.items() if isinstance(v, (int, float)) and not math.isfinite(float(v))]

        # Log visual panels
        try:
            thr = float(res.metrics["thresh_p"])
            frun.run.log({
                "eval/panels": [
                    wandb.Image(make_panel(rgb, lbl, sc, thr), caption=f"{split}:{iid} | RGB | GT+pred | sigmoid")
                    for iid, rgb, lbl, sc in panel_buf
                ]
            })
        except Exception as exc:  # noqa: BLE001
            print(f"[tiny-eval] panel logging skipped: {exc}", flush=True)

        payload = res.forge_payload()
        result = {
            "schema": "roadobs.tiny_rgb_eval/v1",
            "task_id": task_id,
            "job_id": job_id,
            "tag": tag,
            "amd": "AMD-V2-S2-TINY-01",
            "result_label": extra["result_label"],
            "generator_overlap": is_in_gen,
            "captured_utc": captured_utc,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "worker_git_sha": head,
            "worker_git_clean": clean,
            "script_sha256": SCRIPT_SHA256_AT_IMPORT,
            "eval_config": ev_cfg,
            "config_sha256": ev_cfg_sha,
            "ckpt_path": extra["ckpt_path"],
            "ckpt_sha256": ckpt_sha,
            "null_control": null_info,
            "ra60_version": ra60_reg,
            "budget_claim": bclaim.rec if bclaim is not None else None,
            "cache_meta": cache_meta_path,
            "cache_key": ckey,
            "gflops_per_frame": gflops,
            "gflops_error": gflops_err,
            "n_evaluated": len(entries),
            "n_manifest": len(raw_man["items"]),
            "metrics": metrics,
            "paired_bootstrap": comp,
            "kill_gate_vs_e05": kg,
            "e05_fidelity": baselines.get("e05_fidelity"),
            "per_image": payload["per_image"],
            "per_component": payload["per_component"],
            "forge_run_id": frun.run_id,
            "forge_mode": mode,
        }
        result_dir.mkdir(parents=True, exist_ok=True)
        out_json = result_dir / f"{tag}.json"
        out_json.write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
        result["out_json"] = str(out_json)
        result["out_json_sha256"] = sha256_file(out_json)

        frun.log_artifact_file(out_json, name=f"{task_id}-json", artifact_type="evaluation")
        frun.finalize(
            n_evaluated=len(entries),
            n_manifest=len(raw_man["items"]),
            metrics=metrics,
            per_image=payload["per_image"],
            per_component=payload["per_component"],
            allow_nan_keys=allow_nan,
            log_rich_charts=True,
        )
        print(f"[tiny-eval] {split}: AP={metrics['AP']:.4f} FPR95={metrics['FPR95']:.4f} "
              f"f1={metrics['f1_mean']:.4f} r50_256={metrics['recall_bin_50_256']:.4f} "
              f"fp/f={metrics['fp_per_frame']:.3f} lat_p50={metrics['lat_p50_ms']:.1f}ms "
              f"kill_gate={kg.get('kill_gate_pass')} Forge={frun.run_id}", flush=True)
    return result


def _raises(fn: Any, match: str | None = None) -> bool:
    try:
        fn()
    except ValueError as e:
        return match is None or match in str(e)
    return False


def self_test() -> int:
    import torch
    from roadobs import cache_io
    from roadobs.tiny_rgb import TinyRGBDetector

    c: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(dir="/var/tmp") as td:
        tdp = Path(td)
        m = TinyRGBDetector().eval()
        ck = tdp / "dummy.pt"
        torch.save({"state_dict": m.state_dict(), "step": 1, "worker_git_sha": "0" * 40}, ck)
        ck_sha = sha256_file(ck)

        # 1. Non-allowlist CONFIRM split refused
        try:
            evaluate("LaF-train-G2-stride5-229", ck, task_id="st", agent="gemini", mode="disabled", allow_dirty=True)
            c["confirm_split_refused"] = False
        except ValueError:
            c["confirm_split_refused"] = True

        # temporary registry = real consumed v1/v2 (pins hold) and nothing else
        real_reg = json.loads(RA60_VERSIONS_FILE.read_text(encoding="utf-8"))
        empty_reg = tdp / "reg.json"
        empty_reg.write_text(json.dumps({"versions": real_reg["versions"]}), encoding="utf-8")

        # 2. RA-60 refused without null-control JSON
        try:
            evaluate("RA-classic-60", ck, task_id="st", agent="gemini", mode="disabled", allow_dirty=True,
                     ra60_versions_path=empty_reg)
            c["ra60_no_null_ctrl_refused"] = False
        except ValueError as e:
            c["ra60_no_null_ctrl_refused"] = "null-control-json" in str(e)

        # 2b. audit #78 corr. 5: --allow-dirty on RA-60 refused with the real registry or Forge online, and in the CLI
        def _dirty(**kw: Any) -> bool:
            try:
                evaluate("RA-classic-60", ck, task_id="st", agent="gemini", allow_dirty=True, **kw)
            except ValueError as e:
                return "corr. 5" in str(e)
            return False

        def _cli_dirty() -> bool:
            try:
                main(["evaluate", "--split", "RA-classic-60", "--ckpt", str(ck), "--task-id", "st",
                      "--mode", "disabled", "--allow-dirty"])
            except SystemExit as e:
                return "corr. 5" in str(e)
            return False

        c["ra60_allow_dirty_guard"] = (_dirty(mode="disabled") and _dirty(mode="online", ra60_versions_path=empty_reg)
                                       and _cli_dirty())

        # 3. RA-60 refused with SHORTCUT_FAIL null-control JSON
        bad_nc = tdp / "bad_nc.json"
        bad_nc.write_text(json.dumps({
            "schema": "roadobs.tiny_rgb_null_control/v1",
            "ckpt_sha256": ck_sha,
            "verdict": {"verdict": "SHORTCUT_FAIL", "is_shortcut": True, "n1_hit_rate": 0.25, "coco_hit_rate": 0.90},
        }), encoding="utf-8")
        try:
            verify_null_control_pass(bad_nc, ck_sha)
            c["ra60_shortcut_fail_refused"] = False
        except ValueError:
            c["ra60_shortcut_fail_refused"] = True

        # 3b. N3 codec-fingerprint gate (iter #77): mandatory for N1-negative / CS-positive training generators
        base_doc = {"schema": "roadobs.tiny_rgb_null_control/v1", "ckpt_sha256": ck_sha,
                    "verdict": {"verdict": "PASS", "is_shortcut": False, "n1_hit_rate": 0.01, "coco_hit_rate": 0.90}}
        v3_ok = {"control": "n3", "verdict": "PASS", "is_shortcut": False, "n1_hit_rate": 0.02, "coco_hit_rate": 0.90}
        v3_bad = {"control": "n3", "verdict": "SHORTCUT_FAIL", "is_shortcut": True, "n1_hit_rate": 0.40,
                  "coco_hit_rate": 0.90}

        def _try(doc: dict[str, Any], need: bool) -> bool:
            pth = tdp / "nc3.json"
            pth.write_text(json.dumps(doc), encoding="utf-8")
            try:
                verify_null_control_pass(pth, ck_sha, require_n3=need)
                return True
            except ValueError:
                return False

        c["n3_required_flag_from_train_cfg"] = (
            requires_n3({"n1_neg_prob": 0.25, "cs_obj_prob": 0.0}) and requires_n3({"cs_obj_prob": 0.5})
            and not requires_n3({"n1_neg_prob": 0.0, "cs_obj_prob": 0.0}) and not requires_n3(None)
        )
        c["n3_gate_enforced"] = (
            _try(base_doc, False)                                                       # pilot1-style: N1 only
            and not _try(base_doc, True)                                                # pilot2-style w/o N3
            and _try({**base_doc, "verdict_n3": v3_ok, "gate_ra60": "PASS"}, True)
            and not _try({**base_doc, "verdict_n3": v3_bad, "gate_ra60": "FAIL"}, True)
            and not _try({**base_doc, "verdict_n3": v3_bad, "gate_ra60": "FAIL"}, False)  # N3 FAIL never passes
            and not _try({**base_doc, "verdict_n3": v3_ok, "gate_ra60": "FAIL"}, False)
            and not _try({**base_doc, "verdict_n3": {**v3_ok, "n1_hit_rate": 0.11}, "gate_ra60": "PASS"}, True)
        )

        # 4. RA-60 refused when version not registered
        good_nc = tdp / "good_nc.json"
        good_nc.write_text(json.dumps({
            "schema": "roadobs.tiny_rgb_null_control/v1",
            "ckpt_sha256": ck_sha,
            "verdict": {"verdict": "PASS", "is_shortcut": False, "n1_hit_rate": 0.01, "coco_hit_rate": 0.90},
        }), encoding="utf-8")
        # audit #77 corr. 4: the dummy checkpoint has NO train_cfg -> refused before the registry is read
        try:
            evaluate("RA-classic-60", ck, task_id="st", agent="gemini", mode="disabled",
                     null_control_json=good_nc, ra60_versions_path=empty_reg, allow_dirty=True)
            c["ra60_missing_train_cfg_refused"] = False
        except ValueError as e:
            c["ra60_missing_train_cfg_refused"] = "train_cfg" in str(e)
        c["require_train_cfg_unit"] = (_raises(lambda: require_train_cfg({}))
                                       and _raises(lambda: require_train_cfg({"train_cfg": {}}))
                                       and _raises(lambda: require_train_cfg({"train_cfg": None}))
                                       and require_train_cfg({"train_cfg": {"steps": 1}}) == {"steps": 1})
        ck2 = tdp / "dummy_cfg.pt"
        torch.save({"state_dict": m.state_dict(), "step": 1, "worker_git_sha": "0" * 40,
                    "train_cfg": {"steps": 1, "n1_neg_prob": 0.0, "cs_obj_prob": 0.0}}, ck2)
        ck2_sha = sha256_file(ck2)
        good_nc2 = tdp / "good_nc2.json"
        good_nc2.write_text(json.dumps({**json.loads(good_nc.read_text(encoding="utf-8")), "ckpt_sha256": ck2_sha}),
                            encoding="utf-8")
        try:
            evaluate("RA-classic-60", ck2, task_id="st", agent="gemini", mode="disabled",
                     null_control_json=good_nc2, ra60_versions_path=empty_reg, allow_dirty=True)
            c["ra60_unregistered_refused"] = False
        except ValueError as e:
            c["ra60_unregistered_refused"] = "not pre-registered" in str(e)

        # 4b. audit #78 corr. 1/2: delegation to roadobs.ra60_budget (full matrix in its own self-test)
        v3_nopc = tdp / "reg_v3_nopc.json"
        v3_nopc.write_text(json.dumps({"versions": real_reg["versions"] + [
            {"version": 3, "ckpt_sha256": ck_sha, "config_sha256": "x"}]}), encoding="utf-8")
        v1_ins = tdp / "reg_v1_ins.json"
        v1_ins.write_text(json.dumps({"versions": [{"version": 1, "ckpt_sha256": ck_sha, "config_sha256": "x"}]
                                      + [dict(e, version=i + 2) for i, e in enumerate(real_reg["versions"])]}),
                          encoding="utf-8")
        c["ra60_gate_positive_control_enforced"] = (
            _raises(lambda: verify_ra60_version_registered(ck_sha, "x", v3_nopc, gate_doc={}))   # no positive ctrl
            and _raises(lambda: verify_ra60_version_registered(ck_sha, "x", v1_ins, gate_doc={}))  # position-1 insert
            and all(_raises(lambda e=e: verify_ra60_version_registered(e["ckpt_sha256"], e["config_sha256"],
                                                                       gate_doc={}))
                    for e in real_reg["versions"])                                               # consumed
        )
        c["ra60_budget_module_self_test"] = _rb.self_test() == 0
        # audit #79 corr. 1: a temporary registry that matches is verification-only; the real one needs the entry point
        _orig_vr = globals()["verify_ra60_version_registered"]
        globals()["verify_ra60_version_registered"] = lambda *a, **k: {"version_index": 3}
        try:
            c["ra60_temp_registry_verification_only"] = _raises(lambda: evaluate(
                "RA-classic-60", ck2, task_id="st", agent="gemini", mode="disabled", null_control_json=good_nc2,
                ra60_versions_path=empty_reg, allow_dirty=True), "verification-only")
        finally:
            globals()["verify_ra60_version_registered"] = _orig_vr
        c["ra60_real_registry_v1_v2_consumed"] = all(
            e.get("status") == "consumed" and e.get("result_forge_run") for e in real_reg["versions"][:2])

        # 5. RA-60 registry cap > 3 refused
        cap_reg = tdp / "cap_reg.json"
        cap_reg.write_text(json.dumps({"versions": [{"ckpt_sha256": ck_sha, "config_sha256": "x"}] * 4}), encoding="utf-8")
        try:
            verify_ra60_version_registered(ck_sha, "x", cap_reg)
            c["ra60_cap_gt3_refused"] = False
        except ValueError:
            c["ra60_cap_gt3_refused"] = True

        # 6. End-to-end disabled run on 2 DEV-synth frames + cache write/readback (isolated /var/tmp cache_root)
        croot = tdp / "cache"
        croot.mkdir()
        orig_git = globals()["git_head_clean"]
        globals()["git_head_clean"] = lambda: ("a" * 40, True)
        try:
            res = evaluate("DEV-synth-v1", ck, task_id="st-dev", agent="gemini", mode="disabled",
                           save_cache=True, cache_tag="tiny_st", amp_bf16=False, allow_dirty=True,
                           run_dir=tdp / "wandb", result_dir=tdp / "res", cache_root=croot,
                           device_name="cpu", run_baselines=False, limit=2)
        finally:
            globals()["git_head_clean"] = orig_git
        cdir = Path(res["cache_meta"]).parent
        meta, recs = cache_io.load_cache_meta(cdir, expected_cache_key=res["cache_key"])
        c["e2e_devsynth_and_cache_ok"] = (
            res["generator_overlap"] is True
            and res["result_label"] == "in-generator"
            and res["n_evaluated"] == 2
            and meta["n_frames"] == 2
            and len(recs) == 2
            and math.isfinite(res["metrics"]["AP"])
        )

        # 7. Real cached-baseline Fisher + paired bootstrap path on 2 RA-60 frames (no fidelity check on subset)
        from roadobs import manifest_io
        raw_ra, ent_ra, _ = manifest_io.read_manifest_verified(WS / "manifests/road_anomaly_60.json")
        raw_sub = {**raw_ra, "items": raw_ra["items"][:2]}
        ent_sub = ent_ra[:2]
        remap_ra = {str(k): int(v) for k, v in (raw_ra.get("label_remap") or {}).items()}
        lbls_ra = [manifest_io.load_label_verified(it, remap_ra, WS) for it in raw_sub["items"]]
        orig_ref = ALLOWED_SPLITS["RA-classic-60"]["e05_ref_json"]
        ALLOWED_SPLITS["RA-classic-60"]["e05_ref_json"] = None
        try:
            bl = eval_cached_baselines("RA-classic-60", raw_sub, ent_sub, lbls_ra)
        finally:
            ALLOWED_SPLITS["RA-classic-60"]["e05_ref_json"] = orig_ref
        c["cached_baselines_e05_ok"] = ("uem" in bl and "e05" in bl and bl["n_npz_verified"] == 4
                                        and math.isfinite(bl["e05"].metrics["AP"]))

    good = all(c.values())
    print(json.dumps({"v2_tiny_rgb_eval_self_test": "PASS" if good else "FAIL",
                      "n_checks": len(c), "n_pass": sum(c.values()), **c}, indent=2))
    return 0 if good else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("evaluate", "print-version"):
        p = sub.add_parser(name)
        p.add_argument("--split", choices=sorted(ALLOWED_SPLITS), required=True)
        p.add_argument("--ckpt", type=Path, required=True)
        p.add_argument("--no-amp-bf16", action="store_true")
        if name == "evaluate":
            p.add_argument("--task-id", required=True)
            p.add_argument("--agent", default="gemini")
            p.add_argument("--mode", choices=("online", "offline", "disabled"), default="online")
            p.add_argument("--null-control-json", type=Path, default=None)
            p.add_argument("--save-cache", action="store_true")
            p.add_argument("--cache-tag", default=None)
            p.add_argument("--n-boot", type=int, default=N_BOOT)
            p.add_argument("--allow-dirty", action="store_true")
    sub.add_parser("self-test")
    args = ap.parse_args(argv)
    if args.cmd == "self-test":
        return self_test()
    if args.cmd == "print-version":
        spec = ALLOWED_SPLITS[args.split]
        ck_sha = sha256_file(args.ckpt)
        man_sha = sha256_file(WS / spec["manifest"])
        cfg = canonical_eval_config(args.split, ck_sha, man_sha, amp_bf16=not args.no_amp_bf16)
        print(json.dumps({"ckpt_sha256": ck_sha, "config_sha256": config_sha256(cfg), "config": cfg}, indent=2))
        return 0
    if args.allow_dirty and args.split in _rb.BUDGETED_SPLITS:
        raise SystemExit(f"audit #78 corr. 5: --allow-dirty is refused on budgeted split {args.split!r}")
    evaluate(
        args.split, args.ckpt, task_id=args.task_id, agent=args.agent, mode=args.mode,
        null_control_json=args.null_control_json, save_cache=args.save_cache,
        cache_tag=args.cache_tag, amp_bf16=not args.no_amp_bf16, n_boot=args.n_boot,
        allow_dirty=args.allow_dirty,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
