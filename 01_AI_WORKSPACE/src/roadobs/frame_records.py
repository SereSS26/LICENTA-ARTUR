"""Compact per-frame evaluation records on a threshold grid (no score maps on disk), and their exact merge.

Why: the G2 oracle diagnostics (D1 zoom, D2 scale shift, selector-oracle) run for hours and need metrics at
*thresholds chosen after the run* (e.g. the FP-matched threshold ``t_eq`` of PREREG §D1), while AGENTS.md §1.3
forbids keeping score maps on disk. A record keeps, per frame, exactly what the official SMIYC aggregation
consumes:

* ``bc``: the official per-frame ``binary_confusion_matrix`` fields that ``aggregate_dynamic_bins`` reads
  (``bin_edges``, ``tp_rel``, ``fp_rel``, ``num_pos``, ``num_neg``); threshold-independent;
* ``seg[i]``: the official ``segment_metrics(default_instancer(anomaly_p, label, t_i, 50, 10))`` result for
  every stored threshold ``t_i`` (per-GT ``sIoU_gt``; per-prediction ``sIoU_pred`` / ``size_pred`` /
  ``prec_pred``; ``tp/fn/fp`` at the 11 official sIoU thresholds); ``size_gt`` is label-only and stored once.

Every number is a Python ``int`` or a ``float`` written with ``repr`` (JSON round trip is exact), so
``frames_at`` rebuilds ``eval/smiyc_wrapper.FrameRecord`` objects on which the **unchanged**
``pixel_curves`` / ``aggregate_segments`` / ``recall_by_area`` / ``component_rows`` give bit-identical results
to ``SMIYCEvaluator(EvalConfig(fixed_thresh_p=t_i))``. ``scripts/g2_d1_oracle_resolution.py smoke`` checks that
equality on GPU output for every stored threshold.

``make_record`` mirrors ``SMIYCEvaluator.add`` line by line (fp16 cast like ``Evaluation.save_output``,
finiteness after the cast, ROI = ``label < 255``, obstacle-track segment sizes 50 / 10). Callers must put
``eval/`` on ``sys.path`` (``import smiyc_wrapper``), like every other evaluation script here.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np

RECORD_FORMAT: Final[str] = "roadobs.frame_records/v1"
TRACK: Final[str] = "obstacle"   # LaF DEV-real, SMIYC ObstacleTrack segment sizes


def threshold_grid(lo: float = -12.0, hi: float = 4.0, step: float = 0.25) -> list[float]:
    """Uniform grid of llr thresholds; multiples of 0.25 are exact binary floats."""
    n = int(round((hi - lo) / step))
    grid = [lo + step * k for k in range(n + 1)]
    if any(g != round(g, 2) for g in grid):
        raise ValueError("grid values must be exact 2-decimal floats (use a dyadic step such as 0.25)")
    return grid


def _sw() -> Any:
    import smiyc_wrapper as sw  # eval/ on sys.path (frozen, SHA-256 verified)

    return sw


def _floats(a: Any) -> list[float]:
    return [float(x) for x in np.asarray(a).ravel()]


def _ints(a: Any) -> list[int]:
    return [int(x) for x in np.asarray(a).ravel()]


def make_record(score: np.ndarray, label: np.ndarray, thresholds: Sequence[float], *, image_id: str, seq_id: str,
                exact_ap: bool = True) -> dict[str, Any]:
    """Compact record of one frame. ``score``: HxW float (higher = more anomalous); ``label``: HxW {0,1,255}."""
    sw = _sw()
    off = sw.load_official()
    t0 = time.perf_counter()
    score = np.asarray(score)
    label = np.asarray(label)
    if score.ndim != 2 or not np.issubdtype(score.dtype, np.floating):
        raise ValueError(f"{image_id}: score must be a 2-D float array, got {score.dtype}{score.shape}")
    if label.shape != score.shape or not np.issubdtype(label.dtype, np.integer):
        raise ValueError(f"{image_id}: label must be an integer array of shape {score.shape}")
    if not np.all((label == sw.LABEL_ROAD) | (label == sw.LABEL_ANOMALY) | (label == sw.LABEL_VOID)):
        raise ValueError(f"{image_id}: label values must be in {{0, 1, 255}}")
    label = label.astype(np.uint8)
    with np.errstate(over="ignore"):
        anomaly_p = score.astype(np.float16)
    if not np.isfinite(anomaly_p).all():
        raise ValueError(f"{image_id}: non-finite anomaly score (raw or after the float16 cast)")
    roi = label < sw.LABEL_VOID
    n_roi = int(np.count_nonzero(roi))
    if n_roi == 0:
        raise ValueError(f"{image_id}: empty ROI")
    s_roi, y_roi = anomaly_p[roi], label[roi].astype(bool)
    bc = off.binary_confusion_matrix(prob=s_roi, gt_label_bool=y_roi, num_bins=sw.PIX_NUM_BINS,
                                     bin_strategy=sw.PIX_BIN_STRATEGY)
    n_pos = int(np.count_nonzero(y_roi))
    seg_cfg = sw.SEG_CONFIGS[TRACK]
    keys = [sw._siou_key(float(t)) for t in sw.THRESH_SIOU]
    segs: list[dict[str, Any]] = []
    size_gt: list[int] | None = None
    for t in thresholds:
        gt, pred, _ = off.default_instancer(anomaly_p, label, float(t), seg_cfg["thresh_segsize"],
                                            seg_cfg["thresh_instsize"])
        m = off.segment_metrics(gt, pred, sw.THRESH_SIOU)
        sg = _ints(m.size_gt)
        if size_gt is None:
            size_gt = sg
        elif sg != size_gt:
            raise RuntimeError(f"{image_id}: size_gt depends on the threshold (GT instancing must be label-only)")
        segs.append({"sIoU_gt": _floats(m.sIoU_gt), "sIoU_pred": _floats(m.sIoU_pred),
                     "size_pred": _ints(m.size_pred), "prec_pred": _floats(m.prec_pred),
                     "tp": [int(m["tp_" + k]) for k in keys], "fn": [int(m["fn_" + k]) for k in keys],
                     "fp": [int(m["fp_" + k]) for k in keys]})
    rec = {
        "image_id": image_id, "seq_id": seq_id, "hw": [int(score.shape[0]), int(score.shape[1])],
        "n_roi": n_roi, "n_pos": n_pos,
        "ap_image": sw.exact_binary_metrics(s_roi, y_roi)["AP"] if (exact_ap and n_pos) else math.nan,
        "score_roi": [float(s_roi.min()), float(s_roi.astype(np.float64).mean()), float(s_roi.max())],
        "bc": {"bin_edges": _floats(bc.bin_edges), "tp_rel": _ints(bc.tp_rel), "fp_rel": _ints(bc.fp_rel),
               "num_pos": int(bc.num_pos), "num_neg": int(bc.num_neg)},
        "size_gt": size_gt or [],
        "seg": segs,
    }
    rec["record_cpu_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return rec


# --------------------------------------------------------------------------------------
# rebuild official structures
# --------------------------------------------------------------------------------------
def _bc(d: Mapping[str, Any]) -> Any:
    sw = _sw()
    return sw._EasyDict(bin_edges=np.asarray(d["bin_edges"], dtype=np.float64),
                        tp_rel=np.asarray(d["tp_rel"], dtype=np.int64), fp_rel=np.asarray(d["fp_rel"], dtype=np.int64),
                        num_pos=np.int64(d["num_pos"]), num_neg=np.int64(d["num_neg"]))


def _seg(d: Mapping[str, Any], size_gt: Sequence[int]) -> Any:
    sw = _sw()
    out = sw._EasyDict(sIoU_gt=np.asarray(d["sIoU_gt"], dtype=np.float64),
                       sIoU_pred=np.asarray(d["sIoU_pred"], dtype=np.float64),
                       size_gt=np.asarray(size_gt, dtype=np.int64), size_pred=np.asarray(d["size_pred"], dtype=np.int64),
                       prec_pred=np.asarray(d["prec_pred"], dtype=np.float64))
    for j, t in enumerate(sw.THRESH_SIOU):
        k = sw._siou_key(float(t))
        out["tp_" + k] = np.int64(d["tp"][j])
        out["fn_" + k] = np.int64(d["fn"][j])
        out["fp_" + k] = np.int64(d["fp"][j])
    return out


def frames_at(records: Sequence[Mapping[str, Any]], t_index: int | None) -> list[Any]:
    """``FrameRecord`` list for stored threshold ``t_index`` (``None``: pixel-level only, ``seg`` left empty)."""
    sw = _sw()
    return [sw.FrameRecord(image_id=r["image_id"], seq_id=r["seq_id"], n_roi=int(r["n_roi"]), n_pos=int(r["n_pos"]),
                           bc=_bc(r["bc"]), seg=None if t_index is None else _seg(r["seg"][t_index], r["size_gt"]))
            for r in records]


def pixel_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    sw = _sw()
    c = sw.pixel_curves(sw.load_official(), frames_at(records, None))
    return {"AP": float(c.area_PRC), "AUROC": float(c.area_ROC), "FPR95": float(c.tpr95_fpr),
            "best_f1_pixel": float(c.best_f1), "best_f1_threshold": float(c.best_f1_threshold)}


def segment_metrics_at(records: Sequence[Mapping[str, Any]], t_index: int) -> dict[str, float]:
    sw = _sw()
    frames = frames_at(records, t_index)
    return {**sw.aggregate_segments(frames), **sw.recall_by_area(frames)}


def component_rows_at(records: Sequence[Mapping[str, Any]], t_index: int) -> list[dict[str, Any]]:
    return _sw().component_rows(frames_at(records, t_index))


# --------------------------------------------------------------------------------------
# shard files
# --------------------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def write_shard(path: str | Path, header: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> str:
    """Write ``{"format", **header, "records"}`` as gzip JSON (mtime 0, so equal content gives equal bytes)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps({"format": RECORD_FORMAT, **header, "records": list(records)}, allow_nan=True,
                      separators=(",", ":")).encode("utf-8")
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(blob)
    tmp.replace(p)
    return sha256_file(p)


def read_shard(path: str | Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("format") != RECORD_FORMAT:
        raise ValueError(f"{path}: format {data.get('format')!r} != {RECORD_FORMAT}")
    return data


def merge_shards(shards: Sequence[Mapping[str, Any]], manifest_ids: Sequence[str],
                 same_keys: Sequence[str] = ("z", "mode", "thresholds", "t_star", "manifest_sha256", "plan_sha256",
                                             "num_shards", "worker_git_sha"),
                 *, require_clean: bool = False) -> list[dict[str, Any]]:
    """Records of all shards in manifest order. Raises unless every manifest frame appears exactly once and the
    shards agree on ``same_keys`` (same zoom, grid, manifest, shard plan and code). ``require_clean``: every shard
    header must carry ``worker_git_dirty is False`` (production merges; audit #10, observation 3)."""
    if not shards:
        raise ValueError("no shards")
    if require_clean:
        dirty = [int(s.get("shard_index", -1)) for s in shards if s.get("worker_git_dirty") is not False]
        if dirty:
            raise AssertionError(f"shards {dirty} were not produced from a clean git tree (worker_git_dirty)")
    for k in same_keys:
        vals = {json.dumps(s.get(k), sort_keys=True) for s in shards}
        if len(vals) != 1:
            raise AssertionError(f"shards disagree on {k!r}: {sorted(vals)[:3]}")
    idx = sorted(int(s["shard_index"]) for s in shards)
    if idx != list(range(int(shards[0]["num_shards"]))):
        raise AssertionError(f"shard indices {idx} != 0..{int(shards[0]['num_shards']) - 1}")
    by_id: dict[str, dict[str, Any]] = {}
    for s in shards:
        for r in s["records"]:
            if r["image_id"] in by_id:
                raise AssertionError(f"frame {r['image_id']} appears in two shards")
            by_id[r["image_id"]] = r
    missing = [i for i in manifest_ids if i not in by_id]
    extra = sorted(set(by_id) - set(manifest_ids))
    if missing or extra:
        raise AssertionError(f"n_evaluated ({len(by_id)}) != len(manifest) ({len(manifest_ids)}): "
                             f"missing {missing[:5]}, extra {extra[:5]}")
    n_thr = len(shards[0]["thresholds"])
    for r in by_id.values():
        if len(r["seg"]) != n_thr:
            raise AssertionError(f"{r['image_id']}: {len(r['seg'])} seg entries != {n_thr} thresholds")
    return [by_id[i] for i in manifest_ids]


def metrics_equal(a: Mapping[str, Any], b: Mapping[str, Any], keys: Sequence[str]) -> list[str]:
    """Keys whose values differ (exact; NaN == NaN)."""
    bad = []
    for k in keys:
        x, y = a.get(k), b.get(k)
        if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
            continue
        if x != y:
            bad.append(k)
    return bad
