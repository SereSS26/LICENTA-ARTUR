#!/usr/bin/env python3
"""PREREG_V2 §4 dual-regime evaluation: (a) official SMIYC best-pixel-F1 + (b) operational frozen TRAIN-CAL thresh_p.

Pre-registered specification (committed BEFORE any CONFIRM read; audit #65–#69)
-------------------------------------------------------------------------------
1. **Threshold selection criterion:** ``frozen_thresh_p`` is the official SMIYC best pixel-F1 threshold
   (``eval/smiyc_wrapper.py``, ``track="obstacle"``, ``cast_fp16=True``, 768 dynamic percentile bins) computed
   strictly on frozen ``manifests/train_cal_v1.manifest.json`` (295 frames, SHA-256 ``d3e0f272…``, DEC-010).
   Zero parameters or thresholds are fitted on ``DEV-synth``, ``RA-60``, ``LaF-229``, ``SMIYC-OT-val-30``,
   ``SMIYC-AT-val-10``, ``HOLDOUT`` or ``SOS``.
2. **Expert score variants & E05 Fisher definition:**
   - ``uem``: upstream ``uem_dd_z1_fp32`` (``llr``) on ``TRAIN-CAL-v1`` (``V2-10``, ``ijfrtjgw``) and on all
     ``CONFIRM`` splits (``LaF-229``, ``SMIYC-OT-val-30``, ``SMIYC-AT-val-10``) + ``RA-60`` — exact fp32 parity.
   - ``e02_flowclas_raw``: ``FlowCLAS`` F-raw (``flowclas_raw`` on ``TRAIN-CAL-v1`` / ``DEV-synth-v1``,
     ``flowclas_official_sam[score_raw]`` on ``RA-60`` / ``CONFIRM``).
   - ``e03_flowclas_sam``: ``FlowCLAS`` F-official + SAM 2.1 (``flowclas_official_sam[score_sam]``).
   - ``e05_fisher``: 0-parameter Fisher fusion ``S(v) = -log q_U(v) - log q_F(v)`` over predicted hole-filled road
     ``R`` (lower-half fallback if ``|R| < 1000``), using **``uem`` (``uem_dd_z1_fp32[llr]``) + ``E02``
     (``flowclas_raw[score_raw]``)** — identical to ``diag_v2_01.py`` and ``PREREG_V2 §2.2 + §3 slot 3``.
   - ``uem_tf32`` & ``e05_fisher_tf32``: EXPLORE-only informative transfer controls for ``DEV-synth-v1``
     (which is cached with ``uem_dd_z1_tf32_wb9_naive``); refused on ``CONFIRM``.
3. **Seen-source calibration disclosure:** ``TRAIN-CAL-v1`` derives from ``Cityscapes train`` (``cologne``,
   ``tubingen``) + ``COCO train2017``, disjoint from ``TRAIN-FIT`` / ``TRAIN-VAL`` / ``DEV-synth-v1``, but sharing
   source distributions with upstream ``UEM D-D`` and ``FlowCLAS`` pretraining. Baseline regime (b) thresholds are
   therefore calibrated on upstream-seen source distributions and accompanied by the disjoint ``DEV-synth-v1``
   (``Cityscapes val`` + ``COCO val2017``) transfer control.
4. **Frozen cache enforcement:** All ``TRAIN-CAL-v1`` reads go exclusively through ``roadobs.train_cal_cache.open_slot``
   with ``allow_unfrozen=False`` (no ``--allow-unfrozen`` escape hatch). The script asserts:
   ``manifest == "manifests/train_cal_v1.manifest.json"``, ``manifest_frozen is True``, ``verify_frames is True``,
   ``pinned is True``, ``npz_rehashed == 295``, ``n_evaluated == 295``. Every frame read verifies SHA-256 via
   ``read_cached_frame(..., verify_sha=True)`` and logs ``n_npz_sha_verified_at_read`` from
   ``cache_io.npz_sha_verified_count()``.
5. **Governance:** Refuses any FINAL split/path/alias (HOLDOUT, SOS, Street Obstacle Sequences, S.O.S., FS-LaF,
   LaF-NoKnown). For any CONFIRM split, enforces prospective registration in ``configs/method/v2_confirm_registry.json``
   via ``roadobs.governance.require_registered``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

TRAINCAL_DONOR_TRACE = "results/v2/train_cal_v1_donor_trace.json"

VALIDITY_DISCLOSURE = (
    "TRAIN-CAL-v1 derives from Cityscapes train (cologne, tubingen) + COCO train2017, disjoint from TRAIN-FIT, "
    "TRAIN-VAL and DEV-synth-v1, but sharing source datasets with upstream UEM D-D and FlowCLAS pretraining. "
    "Baseline regime (b) thresholds are therefore calibrated on upstream-seen distributions and reported alongside "
    "the disjoint DEV-synth-v1 (Cityscapes val + COCO val2017) transfer control."
)
THRESHOLD_RULE = (
    "Official SMIYC best pixel-F1 threshold (eval/smiyc_wrapper.py, track=obstacle, cast_fp16=True, 768 percentile bins) "
    "computed strictly on frozen manifests/train_cal_v1.manifest.json (295 frames, DEC-010)."
)
E05_FISHER_SPEC = (
    "S(v) = -log q_U(v) - log q_F(v) over UEM predicted hole-filled road R (lower-half fallback if |R| < 1000 px), "
    "combining UEM fp32 llr + FlowCLAS E02 score_raw (PREREG_V2 §2.2 + §3 slot 3)."
)

# Known target splits -> manifest, track, and cache tags per expert family
SPLIT_SPECS: dict[str, dict[str, str]] = {
    "TRAIN-CAL-v1": {
        "manifest": "manifests/train_cal_v1.manifest.json",
        "track": "obstacle",
        "uem_fp32_tag": "uem_dd_z1_fp32",
        "uem_tf32_tag": "uem_dd_z1_tf32_wb9_naive",
        "flowclas_raw_tag": "flowclas_raw",
        "flowclas_sam_tag": "flowclas_official_sam",
    },
    "DEV-synth-v1": {
        "manifest": "manifests/dev_synth_v1.json",
        "track": "obstacle",
        "uem_fp32_tag": "uem_dd_z1_tf32_wb9_naive",
        "uem_tf32_tag": "uem_dd_z1_tf32_wb9_naive",
        "flowclas_raw_tag": "flowclas_raw",
        "flowclas_sam_tag": "flowclas_official_sam",
    },
    "RA-classic-60": {
        "manifest": "manifests/road_anomaly_60.json",
        "track": "anomaly",
        "uem_fp32_tag": "uem_dd_z1_fp32",
        "uem_tf32_tag": "uem_dd_z1_fp32",
        "flowclas_raw_tag": "flowclas_official_sam",
        "flowclas_sam_tag": "flowclas_official_sam",
    },
    "SMIYC-OT-val-30": {
        "manifest": "manifests/smiyc_ot_val_30.json",
        "track": "obstacle",
        "uem_fp32_tag": "uem_dd_z1_fp32",
        "uem_tf32_tag": "uem_dd_z1_fp32",
        "flowclas_raw_tag": "flowclas_official_sam",
        "flowclas_sam_tag": "flowclas_official_sam",
    },
    "SMIYC-AT-val-10": {
        "manifest": "manifests/smiyc_at_val_10.json",
        "track": "anomaly",
        "uem_fp32_tag": "uem_dd_z1_fp32",
        "uem_tf32_tag": "uem_dd_z1_fp32",
        "flowclas_raw_tag": "flowclas_official_sam",
        "flowclas_sam_tag": "flowclas_official_sam",
    },
    "LaF-train-G2-stride5-229": {
        "manifest": "manifests/laf_train_g2_stride5_229.json",
        "track": "obstacle",
        "uem_fp32_tag": "uem_dd_z1_fp32",
        "uem_tf32_tag": "uem_dd_z1_fp32",
        "flowclas_raw_tag": "flowclas_official_sam",
        "flowclas_sam_tag": "flowclas_official_sam",
    },
}

VALID_METHODS = ("uem", "uem_tf32", "e02_flowclas_raw", "e03_flowclas_sam", "e05_fisher", "e05_fisher_tf32", "cache")
BOOT_STATS = ("AP", "f1_mean", "recall_bin_50_256", "recall_bin_256_1024", "fp_per_frame")
N_BOOT, BOOT_SEED = 2000, 0
_EXTRA_FINAL_RE = re.compile(
    r"(street[\s._-]*obstacle[\s._-]*sequence|(^|[^a-z0-9])s\.o\.s\.?($|[^a-z0-9]))",
    re.IGNORECASE,
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def check_target_allowed(split: str, manifest_path: Path | str | None = None) -> None:
    """Refuse HOLDOUT, SOS, Street Obstacle Sequences, S.O.S., FS-LaF, LaF-NoKnown."""
    from roadobs.cache_io import CachePolicyError, check_split_allowed

    check_split_allowed(split, manifest_path)
    texts = [str(split)]
    if manifest_path is not None:
        texts.append(str(manifest_path))
        mp = Path(manifest_path)
        if mp.is_file() and mp.suffix == ".json":
            try:
                mj = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(mj, dict):
                    for k in ("split", "name", "dataset", "source"):
                        if mj.get(k):
                            texts.append(str(mj[k]))
            except (OSError, ValueError):
                pass
    for t in texts:
        if _EXTRA_FINAL_RE.search(t):
            raise CachePolicyError(f"FINAL-tier target refused (SOS alias): {t!r}")


def _resolve_traincal_slots(method: str) -> dict[str, tuple[str, str]]:
    """Return role -> (train_cal_cache slot tag, array key) for frozen TRAIN-CAL-v1."""
    if method == "uem":
        return {"primary": ("uem_dd_z1_fp32", "llr")}
    if method == "uem_tf32":
        return {"primary": ("uem_dd_z1_tf32_wb9_naive", "llr")}
    if method == "e02_flowclas_raw":
        return {"primary": ("flowclas_raw", "score_raw")}
    if method == "e03_flowclas_sam":
        return {"primary": ("flowclas_official_sam", "score_sam")}
    if method == "e05_fisher":
        return {"uem": ("uem_dd_z1_fp32", "llr"), "flowclas": ("flowclas_raw", "score_raw")}
    if method == "e05_fisher_tf32":
        return {"uem": ("uem_dd_z1_tf32_wb9_naive", "llr"), "flowclas": ("flowclas_raw", "score_raw")}
    raise ValueError(f"TRAIN-CAL pinned slot resolution unsupported for method={method!r}")


def _resolve_target_caches(
    split: str,
    method: str,
    *,
    custom_cache_dir: Path | None = None,
    custom_score_key: str | None = None,
) -> dict[str, tuple[Path, str]]:
    """Return role -> (cache_dir, array_key) for the requested method on target ``split``."""
    spec = SPLIT_SPECS[split]
    root = WS / "cache" / "score_maps" / split
    if method == "uem":
        return {"primary": (root / spec["uem_fp32_tag"], "llr")}
    if method == "uem_tf32":
        return {"primary": (root / spec["uem_tf32_tag"], "llr")}
    if method == "e02_flowclas_raw":
        return {"primary": (root / spec["flowclas_raw_tag"], "score_raw")}
    if method == "e03_flowclas_sam":
        return {"primary": (root / spec["flowclas_sam_tag"], "score_sam")}
    if method == "e05_fisher":
        return {
            "uem": (root / spec["uem_fp32_tag"], "llr"),
            "flowclas": (root / spec["flowclas_raw_tag"], "score_raw"),
        }
    if method == "e05_fisher_tf32":
        return {
            "uem": (root / spec["uem_tf32_tag"], "llr"),
            "flowclas": (root / spec["flowclas_raw_tag"], "score_raw"),
        }
    if method == "cache":
        if custom_cache_dir is None or not custom_score_key:
            raise ValueError("method='cache' requires --cache-dir and --score-key")
        return {"primary": (custom_cache_dir.resolve(), custom_score_key)}
    raise ValueError(f"unsupported method {method!r}")


def _cache_pin(cache_dir: Path) -> dict[str, Any]:
    from roadobs.cache_io import load_cache_meta

    meta, _ = load_cache_meta(cache_dir)
    rel = str(cache_dir.relative_to(WS)) if cache_dir.is_relative_to(WS) else str(cache_dir)
    return {
        "dir": rel,
        "schema": meta["schema"],
        "cache_key": meta["cache_key"],
        "git_sha": meta["git_sha"],
        "frames_jsonl_sha256": meta["frames_jsonl_sha256"],
        "n_frames": int(meta["n_frames"]),
    }


def _load_target_caches(
    cache_spec: dict[str, tuple[Path, str]],
    manifest_path: Path,
    n_entries: int,
) -> tuple[dict[str, tuple[Path, dict[str, dict[str, Any]], str]], dict[str, dict[str, Any]]]:
    from roadobs.cache_io import load_cache_meta

    loaded: dict[str, tuple[Path, dict[str, dict[str, Any]], str]] = {}
    pins: dict[str, dict[str, Any]] = {}
    for role, (cdir, key) in cache_spec.items():
        pin = _cache_pin(cdir)
        meta, recs = load_cache_meta(
            cdir,
            expected_cache_key=pin["cache_key"],
            expected_git_sha=pin["git_sha"],
            expected_frames_sha256=pin["frames_jsonl_sha256"],
        )
        if Path(meta["manifest"]).name != manifest_path.name or int(meta["n_frames"]) != n_entries:
            raise ValueError(
                f"cache {cdir} manifest/count mismatch: {meta['manifest']} ({meta['n_frames']}) "
                f"vs {manifest_path.name} ({n_entries})"
            )
        loaded[role] = (cdir, recs, key)
        pins[role] = {**pin, "score_key": key}
    return loaded, pins


def _compute_score(
    method: str,
    image_id: str,
    loaded: dict[str, tuple[Path, dict[str, dict[str, Any]], str]],
) -> np.ndarray:
    from diag_v2_01 import fisher_score, road_reference
    from roadobs.cache_io import read_cached_frame

    if method in ("uem", "uem_tf32", "e02_flowclas_raw", "e03_flowclas_sam", "cache"):
        cdir, recs, key = loaded["primary"]
        arr = read_cached_frame(cdir, recs[image_id], verify_sha=True)[key]
        return arr.astype(np.float32)
    if method in ("e05_fisher", "e05_fisher_tf32"):
        udir, urecs, ukey = loaded["uem"]
        fdir, frecs, fkey = loaded["flowclas"]
        fu = read_cached_frame(udir, urecs[image_id], verify_sha=True)
        ff = read_cached_frame(fdir, frecs[image_id], verify_sha=True)
        if fu[ukey].shape != ff[fkey].shape:
            raise ValueError(f"{image_id}: shape mismatch {fu[ukey].shape} vs {ff[fkey].shape}")
        ref, _ = road_reference(fu["sem_argmax"])
        return fisher_score([fu[ukey].astype(np.float32), ff[fkey].astype(np.float32)], ref)
    raise ValueError(f"unsupported method {method!r}")


def _block_bootstrap_one(res: Any, stat: str, *, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, float]:
    import smiyc_wrapper as sw

    off = sw.load_official()
    blocks: dict[str, list[int]] = {}
    for i, f in enumerate(res.frames):
        blocks.setdefault(f.seq_id, []).append(i)
    bl = [np.asarray(v, dtype=np.int64) for v in blocks.values()]
    rng = np.random.default_rng(seed)
    vals = np.full(n_boot, np.nan)
    for r in range(n_boot):
        idx = np.concatenate([bl[k] for k in rng.integers(0, len(bl), size=len(bl))])
        vals[r] = sw.compute_statistic(stat, [res.frames[i] for i in idx], off)
    valid = vals[np.isfinite(vals)]
    if valid.size == 0:
        return {"lo": math.nan, "hi": math.nan, "n_valid": 0, "n_sequences": len(bl)}
    lo, hi = np.quantile(valid, [0.025, 0.975])
    return {"lo": float(lo), "hi": float(hi), "n_valid": int(valid.size), "n_sequences": len(bl)}


def _safe_paired_bootstrap(
    res_a: Any,
    res_b: Any,
    stat: str,
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    import smiyc_wrapper as sw

    try:
        b = sw.paired_block_bootstrap(res_a, res_b, stat, n_boot=n_boot, seed=seed)
        return {
            "value_a": b.value_a,
            "value_b": b.value_b,
            "delta": b.delta,
            "lo": b.ci_low,
            "hi": b.ci_high,
            "p_delta_le_0": b.p_delta_le_0,
            "n_valid": b.n_valid,
            "n_sequences": b.n_sequences,
        }
    except (ValueError, KeyError) as exc:
        return {"error": str(exc)[:200]}


def calibrate_on_traincal(
    method: str,
    *,
    custom_cache_dir: Path | None = None,
    custom_score_key: str | None = None,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Freeze operational thresh_p strictly on frozen TRAIN-CAL-v1 via ``open_slot(..., allow_unfrozen=False)``."""
    import smiyc_wrapper as sw
    from eval_uem_dd import load_label
    from roadobs.cache_io import CACHE_ROOT, npz_sha_verified_count, slot_dir
    from roadobs.train_cal_cache import SPLIT as TC_SPLIT
    from roadobs.train_cal_cache import locate_manifest, open_slot

    man_p, is_frozen = locate_manifest(allow_unfrozen=False)
    if is_frozen is not True or str(man_p.relative_to(WS)) != "manifests/train_cal_v1.manifest.json":
        raise RuntimeError(f"TRAIN-CAL manifest must be frozen in manifests/, got {man_p} ({is_frozen!r})")
    check_target_allowed(TC_SPLIT, man_p)
    raw = json.loads(man_p.read_text(encoding="utf-8"))
    entries = sw.load_manifest(man_p)

    loaded: dict[str, tuple[Path, dict[str, dict[str, Any]], str]] = {}
    pins: dict[str, dict[str, Any]] = {}
    if method == "cache":
        if custom_cache_dir is None or not custom_score_key:
            raise ValueError("method='cache' requires --cache-dir and --score-key")
        loaded, pins = _load_target_caches(
            {"primary": (custom_cache_dir.resolve(), custom_score_key)}, man_p, len(entries)
        )
    else:
        for role, (tag, key) in _resolve_traincal_slots(method).items():
            meta, recs, _, rep = open_slot(tag, allow_unfrozen=False, verify_frames=True)
            assert rep.get("manifest") == "manifests/train_cal_v1.manifest.json", rep
            assert rep.get("manifest_frozen") is True, rep
            assert rep.get("verify_frames") is True, rep
            assert rep.get("pinned") is True, rep
            assert int(rep.get("npz_rehashed", 0)) == 295 and int(rep.get("n_frames", 0)) == 295, rep
            cdir = slot_dir(CACHE_ROOT, TC_SPLIT, tag)
            loaded[role] = (cdir, recs, key)
            pins[role] = {
                "dir": str(cdir.relative_to(WS)),
                "tag": tag,
                "schema": meta["schema"],
                "cache_key": rep["cache_key"],
                "git_sha": rep["git_sha"],
                "frames_jsonl_sha256": rep["frames_jsonl_sha256"],
                "n_frames": int(rep["n_frames"]),
                "npz_rehashed": int(rep["npz_rehashed"]),
                "manifest_frozen": True,
                "pinned": True,
                "score_key": key,
            }

    ev = sw.SMIYCEvaluator(
        entries,
        sw.EvalConfig(track="obstacle", exact_pixel_metrics=False, spill_dir="/tmp"),
    )
    t0 = time.perf_counter()
    c0 = npz_sha_verified_count()
    for e, item in zip(entries, raw["items"], strict=True):
        lbl_p = WS / item["label"]
        if "label_sha256" in item and sha256_file(lbl_p) != item["label_sha256"]:
            raise ValueError(f"label sha mismatch on {e.image_id}")
        lbl = load_label(lbl_p, raw.get("label_remap", {}))
        score = _compute_score(method, e.image_id, loaded)
        ev.add(e.image_id, score, lbl)
    n_npz_verified = int(npz_sha_verified_count() - c0)
    res = ev.finalize()
    assert res.n_evaluated == 295 and res.n_manifest == 295, (res.n_evaluated, res.n_manifest)
    expected_reads = 295 * len(loaded)
    assert n_npz_verified == expected_reads, f"n_npz_sha_verified_at_read={n_npz_verified} != {expected_reads}"
    wall_s = time.perf_counter() - t0

    donor_p = WS / TRAINCAL_DONOR_TRACE
    out: dict[str, Any] = {
        "schema": "roadobs.traincal_regime_b_calibration/v2",
        "prereg": "PREREG_V2 §4",
        "decision": "DEC-010",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": method,
        "calibration_split": TC_SPLIT,
        "manifest_frozen": True,
        "track": "obstacle",
        "threshold_rule": THRESHOLD_RULE,
        "e05_fisher_spec": E05_FISHER_SPEC if "fisher" in method else None,
        "validity_disclosure": VALIDITY_DISCLOSURE,
        "manifest": str(man_p.relative_to(WS)),
        "manifest_sha256": sha256_file(man_p),
        "donor_trace": TRAINCAL_DONOR_TRACE if donor_p.exists() else None,
        "donor_trace_sha256": sha256_file(donor_p) if donor_p.exists() else None,
        "cache_pins": pins,
        "n_evaluated": res.n_evaluated,
        "n_manifest": res.n_manifest,
        "n_npz_sha_verified_at_read": n_npz_verified,
        "frozen_thresh_p": float(res.thresh_p),
        "frozen_thresh_p_fp16": float(np.float16(res.thresh_p)),
        "traincal_metrics": res.metrics,
        "wall_s": round(wall_s, 2),
    }
    if n_boot > 0:
        out["traincal_bootstrap"] = {
            st: _block_bootstrap_one(res, st, n_boot=n_boot, seed=BOOT_SEED) for st in BOOT_STATS
        }
    return out


def build_eval_config(
    split: str,
    method: str,
    calibration: dict[str, Any],
    *,
    custom_cache_dir: Path | None = None,
    custom_score_key: str | None = None,
) -> tuple[dict[str, Any], Path, dict[str, tuple[Path, dict[str, dict[str, Any]], str]]]:
    import smiyc_wrapper as sw
    from roadobs.governance import tier_of

    if split not in SPLIT_SPECS:
        raise ValueError(f"unknown split {split!r}; known: {sorted(SPLIT_SPECS)}")
    if calibration.get("method") != method:
        raise ValueError(f"calibration method {calibration.get('method')!r} != {method!r}")
    if calibration.get("manifest_frozen") is not True:
        raise ValueError("dual-regime evaluation refuses a calibration from an unfrozen TRAIN-CAL manifest")
    if tier_of(split) == "CONFIRM" and method in ("uem_tf32", "e05_fisher_tf32"):
        raise ValueError(f"CONFIRM split {split!r} uses fp32 UEM cache; use method='uem' / 'e05_fisher', not {method!r}")

    spec = SPLIT_SPECS[split]
    man_p = WS / spec["manifest"]
    check_target_allowed(split, man_p)

    entries = sw.load_manifest(man_p)
    cache_spec = _resolve_target_caches(
        split, method, custom_cache_dir=custom_cache_dir, custom_score_key=custom_score_key
    )
    loaded, pins = _load_target_caches(cache_spec, man_p, len(entries))
    frozen_thresh = float(calibration["frozen_thresh_p"])
    if not math.isfinite(frozen_thresh):
        raise ValueError(f"non-finite frozen_thresh_p={frozen_thresh!r}")

    cfg = {
        "protocol": "PREREG_V2 §4 dual-regime (a+b)",
        "decision": "DEC-010",
        "threshold_rule": THRESHOLD_RULE,
        "e05_fisher_spec": E05_FISHER_SPEC if "fisher" in method else None,
        "validity_disclosure": VALIDITY_DISCLOSURE,
        "method": method,
        "split": split,
        "track": spec["track"],
        "manifest": spec["manifest"],
        "manifest_sha256": sha256_file(man_p),
        "cache_pins": pins,
        "calibration_split": calibration["calibration_split"],
        "calibration_manifest_frozen": True,
        "calibration_manifest_sha256": calibration["manifest_sha256"],
        "calibration_cache_pins": calibration["cache_pins"],
        "frozen_thresh_p": frozen_thresh,
    }
    return cfg, man_p, loaded


def evaluate_dual_regime(
    split: str,
    method: str,
    calibration: dict[str, Any],
    *,
    calibration_path: Path | None = None,
    custom_cache_dir: Path | None = None,
    custom_score_key: str | None = None,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    import smiyc_wrapper as sw
    from eval_uem_dd import load_label
    from roadobs.cache_io import npz_sha_verified_count
    from roadobs.governance import require_registered

    cfg, man_p, loaded = build_eval_config(
        split, method, calibration, custom_cache_dir=custom_cache_dir, custom_score_key=custom_score_key
    )
    spec = SPLIT_SPECS[split]
    frozen_thresh = float(cfg["frozen_thresh_p"])
    raw = json.loads(man_p.read_text(encoding="utf-8"))
    entries = sw.load_manifest(man_p)
    gov = require_registered(split, cfg, manifest_path=man_p)  # CONFIRM requires prospective commit in registry

    big = len(entries) > 100
    ev_a = sw.SMIYCEvaluator(
        entries,
        sw.EvalConfig(track=spec["track"], fixed_thresh_p=None, exact_pixel_metrics=not big,
                      spill_dir="/tmp" if big else None),
    )
    ev_b = sw.SMIYCEvaluator(
        entries,
        sw.EvalConfig(track=spec["track"], fixed_thresh_p=frozen_thresh, exact_pixel_metrics=False),
    )

    t0 = time.perf_counter()
    c0 = npz_sha_verified_count()
    for e, item in zip(entries, raw["items"], strict=True):
        lbl_p = WS / item["label"]
        if "label_sha256" in item and sha256_file(lbl_p) != item["label_sha256"]:
            raise ValueError(f"label sha mismatch on {e.image_id}")
        lbl = load_label(lbl_p, raw.get("label_remap", {}))
        score = _compute_score(method, e.image_id, loaded)
        ev_a.add(e.image_id, score, lbl)
        ev_b.add(e.image_id, score, lbl)
    n_npz_verified = int(npz_sha_verified_count() - c0)
    expected_reads = len(entries) * len(loaded)
    assert n_npz_verified == expected_reads, f"n_npz_sha_verified_at_read={n_npz_verified} != {expected_reads}"

    res_a = ev_a.finalize()
    res_b = ev_b.finalize()
    wall_s = time.perf_counter() - t0

    for k in ("AP", "AUROC", "FPR95"):
        if abs(res_a.metrics[k] - res_b.metrics[k]) > 1e-12:
            raise RuntimeError(f"threshold-free metric drift between regime (a) and (b) for {k}: "
                               f"{res_a.metrics[k]} vs {res_b.metrics[k]}")

    delta_b_minus_a = {
        k: (res_b.metrics[k] - res_a.metrics[k])
        for k in ("f1_mean", "sIoU_gt", "PPV", "fp_per_frame", "recall_bin_50_256",
                  "recall_bin_256_1024", "recall_bin_1024_4096", "recall_bin_4096_inf")
        if k in res_a.metrics and k in res_b.metrics
        and math.isfinite(res_a.metrics[k]) and math.isfinite(res_b.metrics[k])
    }

    boot: dict[str, Any] = {}
    if n_boot > 0:
        for st in BOOT_STATS:
            boot[st] = {
                "regime_a": _block_bootstrap_one(res_a, st, n_boot=n_boot, seed=BOOT_SEED),
                "regime_b": _block_bootstrap_one(res_b, st, n_boot=n_boot, seed=BOOT_SEED),
                "b_minus_a": _safe_paired_bootstrap(res_a, res_b, st, n_boot=n_boot, seed=BOOT_SEED),
            }

    return {
        "schema": "roadobs.dual_regime_eval/v2",
        "prereg": "PREREG_V2 §4",
        "decision": "DEC-010",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "governance": gov,
        "config": cfg,
        "calibration_file": str(calibration_path) if calibration_path else None,
        "calibration_sha256": sha256_file(calibration_path) if calibration_path and calibration_path.is_file() else None,
        "n_evaluated": res_a.n_evaluated,
        "n_manifest": res_a.n_manifest,
        "n_npz_sha_verified_at_read": n_npz_verified,
        "regime_a_official": {
            "thresh_p": float(res_a.thresh_p),
            "thresh_p_is_fixed": False,
            "metrics": res_a.metrics,
        },
        "regime_b_operational": {
            "thresh_p": float(res_b.thresh_p),
            "thresh_p_is_fixed": True,
            "source_split": calibration["calibration_split"],
            "metrics": res_b.metrics,
            "per_image": res_b.per_image,
            "per_component": res_b.per_component,
        },
        "delta_b_minus_a": delta_b_minus_a,
        "bootstrap": boot,
        "wall_s": round(wall_s, 2),
    }


def _method_ckpts(method: str) -> dict[str, Path]:
    from diag_v2_01 import flowclas_ckpts, uem_ckpts

    if method in ("uem", "uem_tf32"):
        return uem_ckpts()
    if method == "e02_flowclas_raw":
        return flowclas_ckpts(with_sam=False)
    if method == "e03_flowclas_sam":
        return flowclas_ckpts(with_sam=True)
    if method in ("e05_fisher", "e05_fisher_tf32"):
        return {**uem_ckpts(), **flowclas_ckpts(with_sam=False)}
    return uem_ckpts()


def _flatten_forge_metrics(res: dict[str, Any]) -> dict[str, Any]:
    from diag_v2_01 import offline_latency_block

    ma = res["regime_a_official"]["metrics"]
    mb = res["regime_b_operational"]["metrics"]
    metrics: dict[str, Any] = {**mb, **offline_latency_block()}
    if "n_npz_sha_verified_at_read" in res:
        metrics["n_npz_sha_verified_at_read"] = float(res["n_npz_sha_verified_at_read"])
    for k, v in ma.items():
        if isinstance(v, (int, float)):
            metrics[f"regime_a_{k}"] = float(v)
    for k, v in mb.items():
        if isinstance(v, (int, float)):
            metrics[f"regime_b_{k}"] = float(v)
    for k, v in res.get("delta_b_minus_a", {}).items():
        if isinstance(v, (int, float)):
            metrics[f"delta_b_minus_a_{k}"] = float(v)
    for st, b in res.get("bootstrap", {}).items():
        for reg_key, prefix in (("regime_a", "ci95_a"), ("regime_b", "ci95_b"), ("b_minus_a", "ci95_b_minus_a")):
            sub = b.get(reg_key, {})
            if "lo" in sub and "hi" in sub:
                metrics[f"{prefix}_{st}_lo"] = float(sub["lo"])
                metrics[f"{prefix}_{st}_hi"] = float(sub["hi"])
            if "delta" in sub:
                metrics[f"{prefix}_{st}_delta"] = float(sub["delta"])
    return {k: (float("nan") if isinstance(v, float) and not math.isfinite(v) else v) for k, v in metrics.items()}


def upload_dual_to_forge(
    res: dict[str, Any],
    *,
    out_json: Path,
    task_id: str,
    stage: str = "exp",
    mode: str = "online",
    group: str = "V2-02-complementarity",
    agent: str = "gemini",
    clean_wait_min: float = 5.0,
    run_dir: Path | None = None,
) -> str | None:
    from diag_v2_01 import _wait_clean_tree
    from roadobs.governance import tier_tags
    from roadobs.tracking import ForgeRun, collect_provenance

    cfg = res["config"]
    split = cfg["split"]
    method = cfg["method"]
    man_p = WS / cfg["manifest"]
    ckpts = _method_ckpts(method)
    if stage == "exp" and mode != "disabled":
        _wait_clean_tree(clean_wait_min)
    prov = collect_provenance(ckpt_paths=ckpts, manifest_path=man_p)
    metrics = _flatten_forge_metrics(res)
    allow_nan = {k for k, v in metrics.items() if isinstance(v, float) and math.isnan(v)}
    reserved = set(prov.as_config()) | {"stage", "task_id", "agent", "split", "prereg_id", "seed", "queue_job_id",
                                        "python", "wandb_version"}
    safe_cfg = {(f"cfg_{k}" if k in reserved else k): v for k, v in cfg.items()}
    safe_cfg["governance"] = res["governance"]
    safe_cfg["script_sha256"] = sha256_file(Path(__file__).resolve())
    safe_cfg["calibration_sha256"] = res.get("calibration_sha256")
    safe_cfg["latency_scope"] = "offline_cpu_from_cache (NaN by design; end-to-end in V2-08-efficiency)"
    safe_cfg["primary_summary_regime"] = "regime_b_operational (frozen TRAIN-CAL thresh_p); regime_a_* also logged"
    kw: dict[str, Any] = {"run_dir": run_dir} if run_dir is not None else {}
    with ForgeRun(
        stage=stage,
        task_id=task_id,
        agent=agent,
        split=split,
        prereg_id="PREREG_V2",
        provenance=prov,
        config=safe_cfg,
        mode=mode,
        tags=(f"group:{group}", "regime:dual-a-b", f"method:{method}", *tier_tags(split)),
        **kw,
    ) as run:
        run.log_artifact_file(out_json, name=f"{task_id}-json", artifact_type="regime-b-eval")
        run.finalize(
            n_evaluated=res["n_evaluated"],
            n_manifest=res["n_manifest"],
            metrics=metrics,
            per_image=res["regime_b_operational"]["per_image"],
            per_component=res["regime_b_operational"]["per_component"] or None,
            allow_nan_keys=allow_nan,
        )
        print(f"[v2_traincal_regime] Forge ({mode}): run_id={run.run_id} url={run.url}", flush=True)
        return run.run_id


def _self_test() -> int:
    """Synthetic-only CPU self-test (reads zero real caches or CONFIRM data; audit #69 corr. 3)."""
    import smiyc_wrapper as sw
    from roadobs.cache_io import CachePolicyError
    from roadobs.governance import GovernanceError, require_registered

    checks: dict[str, bool] = {}

    # 1. FINAL & SOS alias refusals
    for bad in ("HOLDOUT", "SOS", "Street Obstacle Sequences", "S.O.S.", "FS-LaF val", "LaF-NoKnown"):
        refused = False
        try:
            check_target_allowed(bad)
        except CachePolicyError:
            refused = True
        checks[f"refuse_{bad}"] = refused

    # 2. Unregistered CONFIRM target refused
    confirm_refused = False
    try:
        require_registered("LaF-train-G2-stride5-229", {"synthetic_unregistered": True})
    except GovernanceError:
        confirm_refused = True
    checks["refuse_unregistered_confirm"] = confirm_refused

    # 3. Unfrozen calibration refused on all splits
    unfrozen_refused = False
    try:
        build_eval_config(
            "LaF-train-G2-stride5-229",
            "uem",
            {"method": "uem", "manifest_frozen": False, "frozen_thresh_p": 0.5,
             "calibration_split": "TRAIN-CAL-v1", "manifest_sha256": "0" * 64, "cache_pins": {}},
        )
    except ValueError:
        unfrozen_refused = True
    checks["refuse_unfrozen_calibration"] = unfrozen_refused

    # 4. Precision mismatch (uem_tf32) refused on CONFIRM
    tf32_refused = False
    try:
        build_eval_config(
            "LaF-train-G2-stride5-229",
            "uem_tf32",
            {"method": "uem_tf32", "manifest_frozen": True, "frozen_thresh_p": 0.5,
             "calibration_split": "TRAIN-CAL-v1", "manifest_sha256": "0" * 64, "cache_pins": {}},
        )
    except ValueError:
        tf32_refused = True
    checks["refuse_tf32_on_confirm"] = tf32_refused

    # 5. Slot resolver pins exact fp32 UEM + E02 raw for Fisher + E03 SAM
    checks["uem_traincal_slot_is_fp32"] = _resolve_traincal_slots("uem")["primary"] == ("uem_dd_z1_fp32", "llr")
    checks["e05_traincal_slots_fp32_raw"] = _resolve_traincal_slots("e05_fisher") == {
        "uem": ("uem_dd_z1_fp32", "llr"), "flowclas": ("flowclas_raw", "score_raw")
    }
    checks["e03_traincal_slot_sam"] = _resolve_traincal_slots("e03_flowclas_sam")["primary"] == (
        "flowclas_official_sam", "score_sam"
    )

    # 6. Synthetic dual-regime evaluation: AP identical, fixed_thresh_p shifts f1_mean / fp_per_frame
    entries, labels = sw._synthetic(n_seq=4, per_seq=2)
    rng = np.random.default_rng(7)
    scores = {e.image_id: (0.1 + 0.7 * (labels[e.image_id] == 1) + rng.normal(0.0, 0.12, labels[e.image_id].shape)).astype(np.float32)
              for e in entries}
    ev_a = sw.SMIYCEvaluator(entries, sw.EvalConfig(track="obstacle", fixed_thresh_p=None))
    ev_b_opt = sw.SMIYCEvaluator(entries, sw.EvalConfig(track="obstacle", fixed_thresh_p=0.45))
    ev_b_high = sw.SMIYCEvaluator(entries, sw.EvalConfig(track="obstacle", fixed_thresh_p=0.95))
    for e in entries:
        ev_a.add(e.image_id, scores[e.image_id], labels[e.image_id])
        ev_b_opt.add(e.image_id, scores[e.image_id], labels[e.image_id])
        ev_b_high.add(e.image_id, scores[e.image_id], labels[e.image_id])
    ra, rb_opt, rb_hi = ev_a.finalize(), ev_b_opt.finalize(), ev_b_high.finalize()
    checks["ap_invariant_regime_b"] = abs(ra.metrics["AP"] - rb_opt.metrics["AP"]) < 1e-12 and abs(ra.metrics["AP"] - rb_hi.metrics["AP"]) < 1e-12
    checks["thresh_p_fixed_flag"] = (ra.metrics["thresh_p_is_fixed"] == 0.0 and rb_opt.metrics["thresh_p_is_fixed"] == 1.0)
    checks["high_thresh_lowers_f1"] = rb_hi.metrics["f1_mean"] < rb_opt.metrics["f1_mean"]
    b_pair = _safe_paired_bootstrap(ra, rb_hi, "f1_mean", n_boot=100, seed=0)
    checks["paired_bootstrap_works"] = "delta" in b_pair and b_pair["delta"] < 0.0

    # 7. Manifest content with SOS alias refused
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "innocent.json"
        mp.write_text(json.dumps({"split": "Street Obstacle Sequences", "items": []}), encoding="utf-8")
        refused = False
        try:
            check_target_allowed("DEV-test", mp)
        except CachePolicyError:
            refused = True
        checks["refuse_manifest_sos_alias"] = refused

    # 8. Full ForgeRun stage=exp contract path (mode=disabled, synthetic payload, git_state mocked clean)
    import roadobs.tracking as tr
    from roadobs.tracking import REQUIRED_EVAL_SUMMARY_KEYS

    orig_gs = tr.git_state
    tr.git_state = lambda repo=WS: ("f" * 40, False)  # noqa: E731
    try:
        with tempfile.TemporaryDirectory() as td:
            outj = Path(td) / "dual.json"
            outj.write_text("{}", encoding="utf-8")
            base_m = {k: 0.5 for k in REQUIRED_EVAL_SUMMARY_KEYS
                      if k not in ("lat_p50_ms", "lat_p95_ms", "vram_peak_alloc_gib", "vram_peak_reserved_gib")}
            fake_res = {
                "governance": {"tier": "EXPLORE"},
                "config": {"split": "RA-classic-60", "method": "uem", "manifest": "manifests/road_anomaly_60.json"},
                "n_evaluated": 60,
                "n_manifest": 60,
                "n_npz_sha_verified_at_read": 60,
                "regime_a_official": {"metrics": dict(base_m)},
                "regime_b_operational": {
                    "metrics": dict(base_m, thresh_p_is_fixed=1.0),
                    "per_image": [{"image_id": f"i{i}", "seq_id": f"s{i}", "ap_image": 0.5} for i in range(60)],
                    "per_component": [{"image_id": "i0", "seq_id": "s0", "comp_idx": 0, "area_px": 100,
                                       "area_bin": "50_256", "sIoU": 0.5, "hit_frac": 0.5, "hit_50": True}],
                },
                "delta_b_minus_a": {"f1_mean": -0.01},
                "bootstrap": {},
            }
            rid = upload_dual_to_forge(fake_res, out_json=outj, task_id="REGIME-B-selftest", stage="exp",
                                       mode="disabled", clean_wait_min=0.0, run_dir=Path(td))
            flat = _flatten_forge_metrics(fake_res)
            checks["forge_exp_contract_pass"] = rid is not None and flat["n_npz_sha_verified_at_read"] == 60.0
    finally:
        tr.git_state = orig_gs

    checks = {k: bool(v) for k, v in checks.items()}
    good = all(checks.values())
    print(json.dumps({"v2_traincal_regime_self_test": "PASS" if good else "FAIL", "n_checks": len(checks), **checks}, indent=2))
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p_cal = sub.add_parser("calibrate", help="Freeze operational thresh_p strictly on frozen TRAIN-CAL-v1")
    p_cal.add_argument("--methods", nargs="+", default=["uem", "e02_flowclas_raw", "e03_flowclas_sam", "e05_fisher"],
                       choices=VALID_METHODS)
    p_cal.add_argument("--cache-dir", type=Path, default=None)
    p_cal.add_argument("--score-key", type=str, default=None)
    p_cal.add_argument("--n-boot", type=int, default=N_BOOT)
    p_cal.add_argument("--out-json", type=Path, required=True)

    p_ev = sub.add_parser("evaluate", help="Dual-regime (a official + b frozen TRAIN-CAL) evaluation")
    p_ev.add_argument("--split", required=True, choices=sorted(SPLIT_SPECS))
    p_ev.add_argument("--method", required=True, choices=VALID_METHODS)
    p_ev.add_argument("--calibration-json", type=Path, required=True)
    p_ev.add_argument("--cache-dir", type=Path, default=None)
    p_ev.add_argument("--score-key", type=str, default=None)
    p_ev.add_argument("--n-boot", type=int, default=N_BOOT)
    p_ev.add_argument("--print-config-hash", action="store_true",
                      help="Print canonical config + sha256 for prospective CONFIRM registration (no evaluation)")
    p_ev.add_argument("--out-json", type=Path, default=None)
    p_ev.add_argument("--task-id", type=str, default=None, help="If set, log dual-regime run to CoreWeave Forge")
    p_ev.add_argument("--stage", default="exp", choices=("smoke", "debug", "exp"))
    p_ev.add_argument("--mode", default="disabled", choices=("online", "offline", "disabled"))
    p_ev.add_argument("--group", default="V2-02-complementarity")
    p_ev.add_argument("--agent", default="gemini")
    p_ev.add_argument("--clean-wait-min", type=float, default=5.0)

    args = ap.parse_args()
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    if args.self_test:
        return _self_test()
    if args.cmd == "calibrate":
        results = {}
        for m in args.methods:
            print(f"[v2_traincal_regime] calibrating {m} on frozen TRAIN-CAL-v1...", flush=True)
            results[m] = calibrate_on_traincal(
                m,
                custom_cache_dir=args.cache_dir,
                custom_score_key=args.score_key,
                n_boot=args.n_boot,
            )
            print(f"  -> {m}: frozen_thresh_p={results[m]['frozen_thresh_p']:.6f} "
                  f"AP={results[m]['traincal_metrics']['AP']:.4f} "
                  f"f1_mean={results[m]['traincal_metrics']['f1_mean']:.4f} "
                  f"fp/f={results[m]['traincal_metrics']['fp_per_frame']:.3f} "
                  f"npz_verified={results[m]['n_npz_sha_verified_at_read']} ({results[m]['wall_s']}s)", flush=True)
        payload = {
            "schema": "roadobs.traincal_calibration_bundle/v2",
            "decision": "DEC-010",
            "threshold_rule": THRESHOLD_RULE,
            "e05_fisher_spec": E05_FISHER_SPEC,
            "validity_disclosure": VALIDITY_DISCLOSURE,
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "methods": results,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[v2_traincal_regime] wrote {args.out_json}", flush=True)
        return 0
    if args.cmd == "evaluate":
        bundle = json.loads(args.calibration_json.read_text(encoding="utf-8"))
        cal = bundle["methods"][args.method] if "methods" in bundle else bundle
        if args.print_config_hash:
            from roadobs.governance import config_sha256

            cfg, _, _ = build_eval_config(
                args.split, args.method, cal, custom_cache_dir=args.cache_dir, custom_score_key=args.score_key
            )
            print(json.dumps({"config": cfg, "config_sha256": config_sha256(cfg)}, indent=2))
            return 0
        if args.out_json is None:
            ap.error("--out-json is required unless --print-config-hash is set")
        res = evaluate_dual_regime(
            args.split,
            args.method,
            cal,
            calibration_path=args.calibration_json,
            custom_cache_dir=args.cache_dir,
            custom_score_key=args.score_key,
            n_boot=args.n_boot,
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        if args.task_id:
            rid = upload_dual_to_forge(
                res,
                out_json=args.out_json,
                task_id=args.task_id,
                stage=args.stage,
                mode=args.mode,
                group=args.group,
                agent=args.agent,
                clean_wait_min=args.clean_wait_min,
            )
            res["forge_run_id"] = rid
            args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        ma, mb = res["regime_a_official"]["metrics"], res["regime_b_operational"]["metrics"]
        print(json.dumps({
            "split": args.split,
            "method": args.method,
            "thresh_a": round(ma["thresh_p"], 5),
            "thresh_b_frozen": round(mb["thresh_p"], 5),
            "AP": round(ma["AP"], 4),
            "f1_a": round(ma["f1_mean"], 4),
            "f1_b": round(mb["f1_mean"], 4),
            "df1_pp": round(100.0 * (mb["f1_mean"] - ma["f1_mean"]), 2),
            "rec50_256_a": round(ma["recall_bin_50_256"], 4),
            "rec50_256_b": round(mb["recall_bin_50_256"], 4),
            "fp_a": round(ma["fp_per_frame"], 3),
            "fp_b": round(mb["fp_per_frame"], 3),
            "n_npz_sha_verified_at_read": res["n_npz_sha_verified_at_read"],
            "forge_run_id": res.get("forge_run_id"),
        }, indent=2), flush=True)
        return 0
    ap.error("choose --self-test, calibrate, or evaluate")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
