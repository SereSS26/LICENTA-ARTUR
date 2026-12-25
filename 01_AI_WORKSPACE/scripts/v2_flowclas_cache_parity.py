#!/usr/bin/env python3
"""V2-S2 H1 · FlowCLAS cache parity (audit #79 corr. 5, AMD-V2-S2-H1-01-ADD1 (A) as amended by ADD2), CPU only.

H1 reads ``q_F`` from two different FlowCLAS caches: ``score_raw`` of ``flowclas_official_sam`` on RA-60 / LaF-229
and ``score_raw`` of ``flowclas_raw`` on TRAIN-FIT-H1 / TRAIN-VAL / N1-VAL. This script checks they are the same
quantity, **scores only, zero labels**, on **DEV-synth-v1** (both caches exist on the same 484 frames; TRAIN-CAL is
not read).

Unit of ``q_F`` (declared, audit #79 corr. 5): ``score_raw`` = the official FlowCLAS ``AnomalyLikelihoodMap``
``1 - Bilinear(exp(mean_d log p))`` in ``[0, 1]`` (``src/roadobs/inference/flowclas.py``), stored FP16; the
difference is taken after the cast to float32, in those ``[0, 1]`` units.

PASS rule (fixed in this file before the measurement): every frame bit-identical in FP16, **or**
global p99 ``|Δq_F|`` ≤ 0.005 **and** the per-frame p99 ≤ 0.05 on **every** frame. Both the all-pixel set and
the FlowCLAS ``road_pred`` pixels (the model's own road mask from the ``flowclas_raw`` cache, not a label) must
satisfy it. A FAIL blocks every H1 cache job and needs a new addendum.

Usage::

    python scripts/v2_flowclas_cache_parity.py run          # writes results/v2_h1/flowclas_cache_parity_devsynth.json
    python scripts/v2_flowclas_cache_parity.py upload       # audit #80 corr. 3: the pinned JSON -> Forge (CPU)
    python scripts/v2_flowclas_cache_parity.py self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[1]
if str(WS / "src") not in sys.path:
    sys.path.insert(0, str(WS / "src"))

SPLIT = "DEV-synth-v1"
CACHE_A = WS / "cache/score_maps/DEV-synth-v1/flowclas_raw"            # FIT / VAL / N1-VAL source
CACHE_B = WS / "cache/score_maps/DEV-synth-v1/flowclas_official_sam"   # RA-60 / LaF source
KEY = "score_raw"
GLOBAL_P99_MAX = 0.005
FRAME_P99_MAX = 0.05
N_BINS = 20001                      # exact-enough histogram of |Δ| on [0, 1] (bin 5e-5)
OUT = WS / "results/v2_h1/flowclas_cache_parity_devsynth.json"
# audit #80 corr. 3: the measured result (iter #80, ec71446) is pinned; upload refuses any other bytes
RESULT_SHA256 = "75a9e0842af6bcec851c60f5b6f8ecef823a9eb81a1a6077e1699bae02a7f19e"
SCHEMA = "roadobs.flowclas_cache_parity/v1"


def _p99_from_hist(h: np.ndarray) -> float:
    n = int(h.sum())
    if n == 0:
        return float("nan")
    k = int(np.searchsorted(np.cumsum(h), 0.99 * n, side="left"))
    return float(min(k, N_BINS - 1)) / (N_BINS - 1)   # upper-ish edge in [0, 1]


def _hist(d: np.ndarray) -> np.ndarray:
    idx = np.minimum(np.ceil(d * (N_BINS - 1)).astype(np.int64), N_BINS - 1)
    return np.bincount(idx.ravel(), minlength=N_BINS)


def compare_frames(a: np.ndarray, b: np.ndarray, road: np.ndarray) -> dict[str, Any]:
    if a.shape != b.shape or a.dtype != np.float16 or b.dtype != np.float16:
        raise ValueError(f"shape/dtype mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite q_F")
    bit = bool(np.array_equal(a.view(np.uint16), b.view(np.uint16)))
    d = np.abs(a.astype(np.float32) - b.astype(np.float32))
    ha, hr = _hist(d), _hist(d[road])
    return {"bit_identical": bit, "max_abs": float(d.max()), "hist_all": ha, "hist_road": hr,
            "p99_all": _p99_from_hist(ha), "p99_road": _p99_from_hist(hr), "n_road": int(road.sum())}


def verdict(frames: list[dict[str, Any]], h_all: np.ndarray, h_road: np.ndarray) -> dict[str, Any]:
    all_bit = bool(frames) and all(f["bit_identical"] for f in frames)
    g_all, g_road = _p99_from_hist(h_all), _p99_from_hist(h_road)
    worst_all = max((f["p99_all"] for f in frames), default=float("nan"))
    worst_road = max((f["p99_road"] for f in frames if f["n_road"]), default=0.0)
    tol = (g_all <= GLOBAL_P99_MAX and g_road <= GLOBAL_P99_MAX
           and worst_all <= FRAME_P99_MAX and worst_road <= FRAME_P99_MAX)
    return {"verdict": "PASS" if (all_bit or tol) else "FAIL", "all_bit_identical": all_bit,
            "n_bit_identical": sum(f["bit_identical"] for f in frames), "n_frames": len(frames),
            "global_p99_all": g_all, "global_p99_road": g_road, "worst_frame_p99_all": worst_all,
            "worst_frame_p99_road": worst_road, "max_abs": max((f["max_abs"] for f in frames), default=float("nan")),
            "rule": {"global_p99_max": GLOBAL_P99_MAX, "frame_p99_max": FRAME_P99_MAX, "unit": "score_raw [0,1]"}}


def run(cache_a: Path = CACHE_A, cache_b: Path = CACHE_B) -> dict[str, Any]:
    from roadobs import cache_io

    head = subprocess.run(["git", "-C", str(WS), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    clean = not subprocess.run(["git", "-C", str(WS), "status", "--porcelain"], capture_output=True,
                               text=True).stdout.strip()
    meta_a, rec_a = cache_io.load_cache_meta(cache_a)
    meta_b, rec_b = cache_io.load_cache_meta(cache_b)
    for m in (meta_a, meta_b):
        if m.get("split") != SPLIT or m.get("git_dirty") is not False:
            raise ValueError(f"cache {m.get('tag')}: split {m.get('split')!r} / git_dirty {m.get('git_dirty')!r}")
    if meta_a.get("use_sam") is not False or meta_b.get("use_sam") is not True:
        raise ValueError("cache roles swapped (flowclas_raw must be use_sam=False, official_sam use_sam=True)")
    if set(rec_a) != set(rec_b):
        raise ValueError(f"frame sets differ: {len(set(rec_a) ^ set(rec_b))} ids")
    t0 = time.time()
    per: list[dict[str, Any]] = []
    h_all = np.zeros(N_BINS, np.int64)
    h_road = np.zeros(N_BINS, np.int64)
    for iid in rec_a:
        fa = cache_io.read_cached_frame(cache_a, rec_a[iid])
        fb = cache_io.read_cached_frame(cache_b, rec_b[iid])
        r = compare_frames(fa[KEY], fb[KEY], fa["road_pred"].astype(bool))
        h_all += r.pop("hist_all")
        h_road += r.pop("hist_road")
        per.append({"image_id": iid, **r})
    v = verdict(per, h_all, h_road)
    doc = {"schema": SCHEMA, "split": SPLIT, "key": KEY, "labels_read": 0, "git_sha": head, "git_clean": clean,
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "cache_a": {"dir": str(cache_a.relative_to(WS)), "cache_key": meta_a.get("cache_key"),
                       "frames_jsonl_sha256": meta_a.get("frames_jsonl_sha256")},
           "cache_b": {"dir": str(cache_b.relative_to(WS)), "cache_key": meta_b.get("cache_key"),
                       "frames_jsonl_sha256": meta_b.get("frames_jsonl_sha256")},
           **v, "wall_s": round(time.time() - t0, 1),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "frames": [{k: f[k] for k in ("image_id", "bit_identical", "max_abs", "p99_all", "p99_road")}
                      for f in per]}
    return doc


def self_test() -> int:
    c: dict[str, bool] = {}
    rng = np.random.default_rng(0)
    a = rng.random((64, 128)).astype(np.float16)
    road = np.zeros(a.shape, bool)
    road[32:] = True
    r = compare_frames(a, a.copy(), road)
    c["identical_bit"] = r["bit_identical"] and r["max_abs"] == 0.0 and r["p99_all"] == 0.0
    b = (a.astype(np.float32) + 0.002).clip(0, 1).astype(np.float16)
    rb = compare_frames(a, b, road)
    c["small_shift_not_bit_but_tol"] = (not rb["bit_identical"]) and rb["p99_all"] <= GLOBAL_P99_MAX
    v_ok = verdict([{**rb, "image_id": "x"}], rb["hist_all"], rb["hist_road"])
    c["small_shift_pass"] = v_ok["verdict"] == "PASS" and not v_ok["all_bit_identical"]
    big = a.copy()
    big[:2] = (big[:2].astype(np.float32) + 0.5).clip(0, 1).astype(np.float16)   # ~3 % of one frame broken
    frames = [compare_frames(a, a.copy(), road) for _ in range(99)] + [compare_frames(a, big, road)]
    h_a = sum(f["hist_all"] for f in frames)
    h_r = sum(f["hist_road"] for f in frames)
    vb = verdict(frames, h_a, h_r)
    c["one_broken_frame_fails_frame_rule"] = vb["verdict"] == "FAIL" and vb["global_p99_all"] <= GLOBAL_P99_MAX
    c["nonfinite_refused"] = False
    try:
        compare_frames(a, np.full(a.shape, np.nan, np.float16), road)
    except ValueError:
        c["nonfinite_refused"] = True
    c["dtype_refused"] = False
    try:
        compare_frames(a.astype(np.float32), a.astype(np.float32), road)
    except ValueError:
        c["dtype_refused"] = True
    n_ok = sum(c.values())
    print(json.dumps({"v2_flowclas_cache_parity_self_test": "PASS" if n_ok == len(c) else "FAIL",
                      "n_checks": len(c), "n_pass": n_ok, **c}, indent=2))
    return 0 if n_ok == len(c) else 1


def upload() -> int:
    """Audit #80 corr. 3: log the pinned parity JSON (artifact + scalars) in an online Forge run, from a clean tree."""
    from roadobs.tracking import ForgeRun, collect_provenance

    raw = OUT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != RESULT_SHA256:
        raise SystemExit(f"{OUT.name}: sha256 != pinned {RESULT_SHA256[:12]}; upload REFUSED")
    if subprocess.run(["git", "-C", str(WS), "status", "--porcelain"], capture_output=True, text=True).stdout.strip():
        raise SystemExit("v2_flowclas_cache_parity upload: run from a clean tree")
    doc = json.loads(raw.decode("utf-8"))
    scal = {k: float(v) for k, v in doc.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    scal.update({"pass": float(doc["verdict"] == "PASS"), "all_bit_identical": float(doc["all_bit_identical"])})
    cfg = {"parity_result_sha256": RESULT_SHA256, "parity_git_sha": doc["git_sha"],
           "parity_script_sha256": doc["script_sha256"], "cache_a": doc["cache_a"], "cache_b": doc["cache_b"],
           "rule": doc["rule"], "amd": "AMD-V2-S2-H1-01-ADD2 (f) + ADD3 (a)",
           "scope_note": "measured on DEV-synth-v1 (flowclas.py 9bdaa80e vs 675dd40e); RA-60 / LaF equivalence "
                         "(4f11bdc0) is a code argument (ADD3 (a))"}
    with ForgeRun(stage="debug", task_id="V2-S2-H1-flowclas-cache-parity-devsynth", agent="claude", split=SPLIT,
                  prereg_id="PREREG_V2", provenance=collect_provenance(), config=cfg, mode="online",
                  tags=("group:V2-S2-H1", "parity", "scores-only", "labels-read:0")) as frun:
        frun.log_artifact_file(OUT, name="flowclas-cache-parity-devsynth-json", artifact_type="parity")
        frun.finalize(n_evaluated=int(doc["n_frames"]), n_manifest=int(doc["n_frames"]),
                      metrics={f"parity/{k}": v for k, v in scal.items()}, log_rich_charts=False)
        print(f"[parity-upload] Forge run {frun.run_id}: verdict={doc['verdict']} n={doc['n_frames']}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    sub.add_parser("upload")
    sub.add_parser("self-test")
    a = ap.parse_args(argv)
    if a.cmd == "self-test":
        return self_test()
    if a.cmd == "upload":
        return upload()
    if subprocess.run(["git", "-C", str(WS), "status", "--porcelain"], capture_output=True, text=True).stdout.strip():
        raise SystemExit("v2_flowclas_cache_parity: run from a clean tree (result would not be attributable)")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists (write-once)")
    doc = run()
    if not doc["git_clean"]:
        raise SystemExit("v2_flowclas_cache_parity: tree became dirty during the run")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(doc, indent=1) + "\n").encode("utf-8")
    OUT.write_bytes(raw)
    print(json.dumps({k: v for k, v in doc.items() if k != "frames"}, indent=1))
    print(f"result_sha256={hashlib.sha256(raw).hexdigest()}")
    return 0 if doc["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
