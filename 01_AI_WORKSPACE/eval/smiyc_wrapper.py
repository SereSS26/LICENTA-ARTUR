#!/usr/bin/env python3
"""SMIYC evaluation adapter over ``third_party/road-anomaly-benchmark`` (pinned, unmodified).

What is official and what is ours
---------------------------------
* **Official code, verbatim.** ``binary_confusion_matrix``, ``aggregate_dynamic_bins``,
  ``curves_from_cmats``, ``default_instancer`` and ``segment_metrics`` are extracted with
  ``ast`` from the pinned benchmark sources (SHA-256 checked before ``exec``) and run in a
  namespace that only supplies ``np`` (with ``np.trapz -> np.trapezoid`` for NumPy >= 2.4),
  ``EasyDict``, ``scipy.ndimage.label`` and a silenced ``print``. Importing the benchmark
  package itself is avoided (it needs h5py / pandas / matplotlib and breaks on NumPy 2.x).
* **Official protocol.** Pixel metrics = ``PixBinaryClass`` (768 percentile bins per frame,
  dynamic aggregation). Component metrics = ``SegEval-ObstacleTrack`` (segsize 50 / instsize 10)
  or ``SegEval-AnomalyTrack`` (500 / 100), sIoU thresholds ``linspace(.25,.75,11)``, threshold
  ``thresh_p`` = best pixel-F1 threshold of the same run (official default) unless a fixed
  operational threshold is given. Scores are cast to float16 like ``Evaluation.save_output``.
* **Ours (anti-reward-hacking + analysis).** ``n_evaluated == len(manifest)`` (same id set),
  ``np.isfinite`` on every score map *after* the fp16 cast (catches |x| > 65504), label values in
  {0, 1, 255}, non-empty ROI; recall per GT-area bin (50-256, 256-1024, 1024-4096, 4096+ px,
  plus a reported-only ``lt50`` bin); exact (sklearn / torchmetrics-equivalent) AP / AUROC /
  FPR95 for UEM-paper parity; paired block bootstrap over sequences (2000 replicates).

Usage (inference runner, in-process — no score maps are written to disk)::

    sys.path.insert(0, str(WORKSPACE / "eval")); import smiyc_wrapper as sw
    manifest = sw.load_manifest("manifests/ra_classic.json")
    ev = sw.SMIYCEvaluator(manifest, sw.EvalConfig(track="anomaly"))
    for entry in manifest:
        ev.add(entry.image_id, score_hw, label_hw)        # label: 0 road / 1 anomaly / 255 void
    res = ev.finalize()
    run.finalize(**res.forge_payload())                    # roadobs.tracking.ForgeRun
    bs = sw.paired_block_bootstrap(res_baseline, res_method, "f1_mean")

CLI::

    python eval/smiyc_wrapper.py selftest     # synthetic: GT -> AP = 1.0, noise -> AP ~ prevalence
    python eval/smiyc_wrapper.py sources      # pinned official sources and their SHA-256
"""

from __future__ import annotations

import argparse
import ast
import builtins
import copy
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import types
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from scipy import ndimage

# --------------------------------------------------------------------------------------
# Pinned official sources
# --------------------------------------------------------------------------------------
WORKSPACE_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
SMIYC_ROOT: Final[Path] = Path(os.environ.get("ROADOBS_SMIYC_ROOT",
                                              WORKSPACE_ROOT / "third_party" / "road-anomaly-benchmark"))
SMIYC_COMMIT: Final[str] = "1c7804e0749686452eb02bbcfb81234e38795f8a"  # informational; sources pinned by SHA-256
_M: Final[str] = "road_anomaly_benchmark/metrics"
PINNED_SOURCES: Final[dict[str, tuple[str, tuple[str, ...]]]] = {
    f"{_M}/pixel_classification.py": (
        "01ce3c115d45f9352f114e99b0d79e37f961d70f629079e5307f69d7e752d6a7",
        ("binary_confusion_matrix", "MetricPixelClassification.aggregate_dynamic_bins")),
    f"{_M}/pixel_classification_curves.py": (
        "13045755ac61eb97facd04b54325743c47e34bd4d8489d688e5a2c7cf5672852",
        ("curves_from_cmats",)),
    f"{_M}/instance_segmentation.py": (
        "2f49978db1b3e8cb0a68834ee1dbfc98e1b72aea9b27d52eff89f754dde04674",
        ("default_instancer", "segment_metrics")),
}

# Official configs: pixel_classification.py L139-143 ('PixBinaryClass'),
# instance_segmentation.py L198-220 ('SegEval-AnomalyTrack' / 'SegEval-ObstacleTrack').
PIX_NUM_BINS: Final[int] = 768
PIX_BIN_STRATEGY: Final[str] = "percentiles"
THRESH_SIOU: Final[np.ndarray] = np.linspace(0.25, 0.75, 11, endpoint=True)
Track = Literal["obstacle", "anomaly"]
SEG_CONFIGS: Final[dict[str, dict[str, int]]] = {
    "obstacle": {"thresh_segsize": 50, "thresh_instsize": 10},
    "anomaly": {"thresh_segsize": 500, "thresh_instsize": 100},
}

# GT-component area bins in native pixels (lower-inclusive). 'lt50' is reported, not in the population.
AREA_BINS: Final[tuple[tuple[str, float, float], ...]] = (
    ("lt50", 0, 50), ("50_256", 50, 256), ("256_1024", 256, 1024),
    ("1024_4096", 1024, 4096), ("4096_inf", 4096, math.inf),
)
N_BOOT: Final[int] = 2000
LABEL_ROAD, LABEL_ANOMALY, LABEL_VOID = 0, 1, 255


class EvalContractError(AssertionError):
    """Evaluation contract violation (skipped images, unknown ids, ...). Survives ``python -O``."""


# --------------------------------------------------------------------------------------
# Loading the official functions
# --------------------------------------------------------------------------------------
class _EasyDict(dict):  # minimal stand-in for easydict.EasyDict (attribute + item access)
    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


class _NumpyCompat(types.ModuleType):
    """``np`` for the official code: identical NumPy, plus ``trapz`` (removed in NumPy 2.4)."""

    def __getattr__(self, name: str) -> Any:
        if name == "trapz":
            return getattr(np, "trapezoid", None) or np.trapz  # type: ignore[attr-defined]
        return getattr(np, name)


def _quiet_print(*_args: Any, **_kwargs: Any) -> None:
    return None


@dataclass(frozen=True, slots=True)
class OfficialSMIYC:
    binary_confusion_matrix: Callable[..., Any]
    aggregate_dynamic_bins: Callable[..., Any]
    curves_from_cmats: Callable[..., Any]
    default_instancer: Callable[..., Any]
    segment_metrics: Callable[..., Any]
    source_sha256: dict[str, str]


def _extract_functions(source: str, qualnames: Sequence[str], filename: str) -> list[ast.stmt]:
    tree = ast.parse(source, filename=filename)
    nodes: list[ast.stmt] = []
    for qual in qualnames:
        body: list[ast.stmt] = tree.body
        node: ast.stmt | None = None
        for part in qual.split("."):
            node = next((n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part), None)
            if node is None:
                raise ImportError(f"{qual} not found in {filename}")
            body = node.body
        if not isinstance(node, ast.FunctionDef):
            raise ImportError(f"{qual} in {filename} is not a function")
        fn = copy.deepcopy(node)
        fn.decorator_list = []  # @staticmethod -> plain function
        nodes.append(fn)
    return nodes


_OFFICIAL: OfficialSMIYC | None = None


def load_official(root: Path = SMIYC_ROOT) -> OfficialSMIYC:
    """Extract + exec the pinned official functions (cached). Raises on any source drift."""
    global _OFFICIAL
    if _OFFICIAL is not None:
        return _OFFICIAL
    ns: dict[str, Any] = {"__builtins__": builtins, "__name__": "smiyc_official", "np": _NumpyCompat("numpy"),
                          "EasyDict": _EasyDict, "label": ndimage.label, "print": _quiet_print}
    shas: dict[str, str] = {}
    for rel, (expected_sha, qualnames) in PINNED_SOURCES.items():
        path = root / rel
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != expected_sha:
            raise RuntimeError(f"SMIYC source drift: {path} sha256={sha}, pinned {expected_sha}. "
                               "third_party/ must stay at the pinned commit; re-pinning needs both agents.")
        shas[rel] = sha
        module = ast.Module(body=_extract_functions(raw.decode("utf-8"), qualnames, str(path)), type_ignores=[])
        exec(compile(module, filename=str(path), mode="exec"), ns)  # noqa: S102 - pinned, hash-verified source
    _OFFICIAL = OfficialSMIYC(
        binary_confusion_matrix=ns["binary_confusion_matrix"], aggregate_dynamic_bins=ns["aggregate_dynamic_bins"],
        curves_from_cmats=ns["curves_from_cmats"], default_instancer=ns["default_instancer"],
        segment_metrics=ns["segment_metrics"], source_sha256=shas)
    return _OFFICIAL


# --------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ManifestEntry:
    image_id: str
    seq_id: str


_LAF_RE: Final[re.Pattern[str]] = re.compile(r"^(\d{2})_(.+)_(\d{6})_(\d{6})$")  # tracks.py L344
_ID_SUFFIXES: Final[tuple[str, ...]] = ("_leftImg8bit",)


def infer_seq_id(image_id: str) -> str:
    """LostAndFound ``{scene:02d}_{name}_{seq:06d}_{t:06d}`` -> ``{scene}_{name}_{seq}``; else the image
    itself is its own block (e.g. Road Anomaly). Manifests should carry an explicit ``seq_id``."""
    m = _LAF_RE.match(image_id)
    return f"{m[1]}_{m[2]}_{m[3]}" if m else image_id


def _image_id_from_path(rel: str) -> str:
    stem = Path(rel).name.split(".", 1)[0]
    for suf in _ID_SUFFIXES:
        stem = stem.removesuffix(suf)
    return stem


def _entry(item: Any) -> ManifestEntry:
    if isinstance(item, str):
        iid = _image_id_from_path(item) if ("/" in item or "." in item) else item
        return ManifestEntry(iid, infer_seq_id(iid))
    if isinstance(item, Mapping):
        iid = item.get("image_id") or item.get("fid") or item.get("id")
        if not iid and item.get("image"):
            iid = _image_id_from_path(str(item["image"]))
        if not iid:
            raise ValueError(f"manifest item without image_id: {item}")
        return ManifestEntry(str(iid), str(item.get("seq_id") or infer_seq_id(str(iid))))
    raise ValueError(f"unsupported manifest item: {item!r}")


def load_manifest(path: str | os.PathLike[str]) -> list[ManifestEntry]:
    """JSON / YAML (list, or mapping with ``items`` | ``frames`` | ``images``) or text lines
    ``[<sha256>  ]<relpath>``. Duplicated image ids are rejected."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    data: Any
    if p.suffix == ".json":
        data = json.loads(text)
    elif p.suffix in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(text)
    else:
        data = [ln.split()[-1] for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if isinstance(data, Mapping):
        key = next((k for k in ("items", "frames", "images") if k in data), None)
        if key is None:
            raise ValueError(f"{p}: mapping manifest needs an 'items' / 'frames' / 'images' list")
        data = data[key]
    entries = [_entry(x) for x in data]
    return validate_manifest(entries)


def validate_manifest(entries: Sequence[ManifestEntry]) -> list[ManifestEntry]:
    seen: set[str] = set()
    dups: list[str] = []
    for e in entries:
        if e.image_id in seen:
            dups.append(e.image_id)
        seen.add(e.image_id)
    if dups:
        raise EvalContractError(f"duplicated image ids in manifest: {dups[:5]}")
    if not entries:
        raise EvalContractError("empty manifest")
    return list(entries)


# --------------------------------------------------------------------------------------
# Exact pixel metrics (sklearn average_precision_score / torchmetrics-equivalent)
# --------------------------------------------------------------------------------------
def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or np.trapz  # type: ignore[attr-defined]
    return float(fn(y, x))


def exact_binary_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Exact AP (step-wise), AUROC and FPR at the first TPR >= 0.95 (UEM ``FPR95`` definition)."""
    s = np.asarray(scores).ravel()
    y = np.asarray(labels, dtype=bool).ravel()
    n_pos = int(np.count_nonzero(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return {"AP": math.nan, "AUROC": math.nan, "FPR95": math.nan}
    order = np.argsort(s, kind="stable")[::-1]
    s_sorted, y_sorted = s[order], y[order]
    thr_idx = np.concatenate([np.flatnonzero(s_sorted[1:] != s_sorted[:-1]), [y.size - 1]])
    tps = np.cumsum(y_sorted, dtype=np.int64)[thr_idx]
    fps = (thr_idx + 1) - tps
    precision = tps / (tps + fps)
    recall = tps / n_pos
    fpr = fps / n_neg
    return {
        "AP": float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision)),
        "AUROC": _trapezoid(np.concatenate([[0.0], recall]), np.concatenate([[0.0], fpr])),
        "FPR95": float(fpr[int(np.argmax(recall >= 0.95))]),
    }


# --------------------------------------------------------------------------------------
# Aggregation (shared by finalize() and the bootstrap: one code path)
# --------------------------------------------------------------------------------------
@dataclass(slots=True)
class FrameRecord:
    image_id: str
    seq_id: str
    n_roi: int
    n_pos: int
    bc: Any                 # official per-frame binary confusion (EasyDict)
    seg: Any = None         # official segment_metrics() result


def area_bin(area_px: float) -> str:
    for name, lo, hi in AREA_BINS:
        if lo <= area_px < hi:
            return name
    raise ValueError(area_px)


def _siou_key(t: float) -> str:
    return str(int(t * 100))  # same key formula as the official segment_metrics()/aggregate()


def pixel_curves(off: OfficialSMIYC, frames: Sequence[FrameRecord]) -> Any:
    ag = off.aggregate_dynamic_bins([f.bc for f in frames])
    return off.curves_from_cmats(ag.cmat, ag.thresholds)


def aggregate_segments(frames: Sequence[FrameRecord]) -> dict[str, float]:
    """Mirror of the official ``MetricSegment.aggregate`` (instance_segmentation.py L297-342), with
    NaN instead of ZeroDivisionError on empty sets, plus ``fp_per_frame``."""
    segs = [f.seg for f in frames]
    if any(s is None for s in segs):
        raise RuntimeError("segment metrics missing for some frames")
    n_gt = sum(len(s.sIoU_gt) for s in segs)
    n_pred = sum(len(s.sIoU_pred) for s in segs)
    out: dict[str, float] = {
        "sIoU_gt": sum(float(np.sum(s.sIoU_gt)) for s in segs) / n_gt if n_gt else math.nan,
        "sIoU_pred": sum(float(np.sum(s.sIoU_pred)) for s in segs) / n_pred if n_pred else math.nan,
        "PPV": sum(float(np.sum(s.prec_pred)) for s in segs) / n_pred if n_pred else math.nan,
    }
    acc = {"tp_mean": 0.0, "fn_mean": 0.0, "fp_mean": 0.0, "f1_mean": 0.0}
    for t in THRESH_SIOU:
        k = _siou_key(float(t))
        tp = sum(s["tp_" + k] for s in segs)
        fn = sum(s["fn_" + k] for s in segs)
        fp = sum(s["fp_" + k] for s in segs)
        denom = 2 * tp + fn + fp
        f1 = (2 * tp) / denom if denom else math.nan
        if t in [0.25, 0.50, 0.75]:
            out.update({f"tp_{k}": float(tp), f"fn_{k}": float(fn), f"fp_{k}": float(fp), f"f1_{k}": f1})
        acc["tp_mean"] += tp
        acc["fn_mean"] += fn
        acc["fp_mean"] += fp
        acc["f1_mean"] += f1
    out.update({k: v / len(THRESH_SIOU) for k, v in acc.items()})
    out["fp_per_frame"] = out["fp_mean"] / len(frames)
    return out


def component_rows(frames: Sequence[FrameRecord]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for f in frames:
        for j, (siou, size) in enumerate(zip(f.seg.sIoU_gt, f.seg.size_gt, strict=True)):
            rows.append({"image_id": f.image_id, "seq_id": f.seq_id, "comp_idx": j, "area_px": int(size),
                         "area_bin": area_bin(float(size)), "sIoU": float(siou),
                         "hit_frac": float(np.mean(siou >= THRESH_SIOU)), "hit_50": bool(siou >= 0.5)})
    return rows


def recall_by_area(frames: Sequence[FrameRecord]) -> dict[str, float]:
    """Recall per GT-area bin = mean over components of the fraction of the 11 official sIoU
    thresholds at which the component is a TP (consistent with the official mean F1)."""
    hits: dict[str, list[float]] = {name: [] for name, _, _ in AREA_BINS}
    for f in frames:
        for siou, size in zip(f.seg.sIoU_gt, f.seg.size_gt, strict=True):
            hits[area_bin(float(size))].append(float(np.mean(siou >= THRESH_SIOU)))
    out: dict[str, float] = {}
    for name, vals in hits.items():
        out[f"recall_bin_{name}"] = float(np.mean(vals)) if vals else math.nan
        out[f"n_comp_bin_{name}"] = float(len(vals))
    return out


def compute_statistic(name: str, frames: Sequence[FrameRecord], off: OfficialSMIYC | None = None) -> float:
    """Dataset-level statistic on a (possibly resampled) list of frames."""
    off = off or load_official()
    if name in ("AP", "AUROC", "FPR95"):
        c = pixel_curves(off, frames)
        return float({"AP": c.area_PRC, "AUROC": c.area_ROC, "FPR95": c.tpr95_fpr}[name])
    if name.startswith(("recall_bin_", "n_comp_bin_")):
        return recall_by_area(frames)[name]
    seg = aggregate_segments(frames)
    if name not in seg:
        raise KeyError(f"unknown statistic {name!r}")
    return float(seg[name])


# --------------------------------------------------------------------------------------
# Evaluator
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class EvalConfig:
    track: Track = "obstacle"
    cast_fp16: bool = True                 # official Evaluation.save_output stores float16
    fixed_thresh_p: float | None = None    # operational threshold (fixed on DEV); None = official best-F1
    exact_pixel_metrics: bool = True       # keeps ROI scores in RAM (fp16); disable for large splits
    max_exact_pixels: int = 400_000_000
    spill_dir: str | None = None           # temp fp16 maps for the 2nd (component) pass; deleted at finalize


@dataclass(frozen=True, slots=True)
class EvalResult:
    config: EvalConfig
    thresh_p: float
    n_evaluated: int
    n_manifest: int
    metrics: dict[str, float]
    undefined_keys: tuple[str, ...]
    per_image: list[dict[str, Any]]
    per_component: list[dict[str, Any]]
    frames: list[FrameRecord] = field(repr=False)
    source_sha256: dict[str, str] = field(default_factory=dict)

    def forge_payload(self) -> dict[str, Any]:
        """Keyword arguments for ``roadobs.tracking.ForgeRun.finalize``."""
        return {"n_evaluated": self.n_evaluated, "n_manifest": self.n_manifest, "metrics": self.metrics,
                "per_image": self.per_image, "per_component": self.per_component,
                "allow_nan_keys": self.undefined_keys}


class _FrameStore:
    """fp16 score + uint8 label maps kept for the component pass (RAM or a temp dir)."""

    def __init__(self, spill_dir: str | None) -> None:
        self._mem: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._dir = Path(tempfile.mkdtemp(prefix="smiyc_fp16_", dir=spill_dir)) if spill_dir else None
        if self._dir is not None:  # also removed if the run crashes before finalize()
            weakref.finalize(self, shutil.rmtree, self._dir, True)

    def put(self, idx: int, score: np.ndarray, label: np.ndarray) -> None:
        if self._dir is None:
            self._mem[idx] = (score, label)
        else:
            np.save(self._dir / f"{idx}_s.npy", score)
            np.save(self._dir / f"{idx}_l.npy", label)

    def get(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        if self._dir is None:
            return self._mem[idx]
        return np.load(self._dir / f"{idx}_s.npy"), np.load(self._dir / f"{idx}_l.npy")

    def close(self) -> None:
        self._mem.clear()
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)


class SMIYCEvaluator:
    def __init__(self, manifest: Sequence[ManifestEntry], config: EvalConfig | None = None) -> None:
        self.config = config or EvalConfig()
        if self.config.track not in SEG_CONFIGS:
            raise ValueError(f"track must be one of {sorted(SEG_CONFIGS)}")
        if self.config.spill_dir is not None and not self.config.cast_fp16:
            raise ValueError("spill_dir requires cast_fp16=True (no FP32 maps on disk)")
        self.manifest = validate_manifest(manifest)
        self._index = {e.image_id: i for i, e in enumerate(self.manifest)}
        self._seg_cfg = SEG_CONFIGS[self.config.track]
        self._off = load_official()
        self._frames: dict[str, FrameRecord] = {}
        self._rows: dict[str, dict[str, Any]] = {}
        self._store = _FrameStore(self.config.spill_dir) if self.config.fixed_thresh_p is None else None
        self._exact_s: list[np.ndarray] = []
        self._exact_y: list[np.ndarray] = []
        self._n_exact = 0
        self._finalized = False

    @property
    def n_evaluated(self) -> int:
        return len(self._frames)

    def _segment(self, anomaly_p: np.ndarray, label: np.ndarray, thresh_p: float) -> Any:
        gt, pred, _ = self._off.default_instancer(anomaly_p, label, thresh_p, self._seg_cfg["thresh_segsize"],
                                                  self._seg_cfg["thresh_instsize"])
        return self._off.segment_metrics(gt, pred, THRESH_SIOU)

    def add(self, image_id: str, score: np.ndarray, label: np.ndarray) -> None:
        """Register one frame. ``score``: HxW float (higher = more anomalous); ``label``: HxW {0,1,255}."""
        if self._finalized:
            raise EvalContractError("add() after finalize()")
        if image_id not in self._index:
            raise EvalContractError(f"image {image_id!r} is not in the manifest")
        if image_id in self._frames:
            raise EvalContractError(f"image {image_id!r} evaluated twice")
        score = np.asarray(score)
        label = np.asarray(label)
        if score.ndim != 2 or not np.issubdtype(score.dtype, np.floating):
            raise ValueError(f"{image_id}: score must be a 2-D float array, got {score.dtype}{score.shape}")
        if label.shape != score.shape or not np.issubdtype(label.dtype, np.integer):
            raise ValueError(f"{image_id}: label must be an integer array of shape {score.shape}, "
                             f"got {label.dtype}{label.shape}")
        if not np.all((label == LABEL_ROAD) | (label == LABEL_ANOMALY) | (label == LABEL_VOID)):
            raise ValueError(f"{image_id}: label values must be in {{0, 1, 255}}, got {np.unique(label)[:10]}")
        label = label.astype(np.uint8)  # always a copy: maps may be kept until finalize()
        with np.errstate(over="ignore"):  # overflow is reported below as a non-finite score
            anomaly_p = score.astype(np.float16 if self.config.cast_fp16 else np.float32)
        if not np.isfinite(anomaly_p).all():
            where = "after float16 cast (|score| > 65504?)" if np.isfinite(score).all() else "in the raw score"
            raise ValueError(f"{image_id}: non-finite anomaly score {where}")
        roi = label < LABEL_VOID
        n_roi = int(np.count_nonzero(roi))
        if n_roi == 0:
            raise ValueError(f"{image_id}: empty ROI (all pixels are void)")
        s_roi, y_roi = anomaly_p[roi], label[roi].astype(bool)
        bc = self._off.binary_confusion_matrix(prob=s_roi, gt_label_bool=y_roi, num_bins=PIX_NUM_BINS,
                                               bin_strategy=PIX_BIN_STRATEGY)
        idx = self._index[image_id]
        rec = FrameRecord(image_id=image_id, seq_id=self.manifest[idx].seq_id, n_roi=n_roi,
                          n_pos=int(np.count_nonzero(y_roi)), bc=bc)
        if self.config.fixed_thresh_p is not None:
            rec.seg = self._segment(anomaly_p, label, self.config.fixed_thresh_p)
        else:
            assert self._store is not None
            self._store.put(idx, anomaly_p, label)
        if self.config.exact_pixel_metrics:
            self._n_exact += n_roi
            if self._n_exact > self.config.max_exact_pixels:
                raise MemoryError(f"exact pixel metrics exceed {self.config.max_exact_pixels} px; "
                                  "use EvalConfig(exact_pixel_metrics=False) for this split")
            self._exact_s.append(s_roi)
            self._exact_y.append(y_roi)
        self._frames[image_id] = rec
        self._rows[image_id] = {"image_id": image_id, "seq_id": rec.seq_id, "height": int(score.shape[0]),
                                "width": int(score.shape[1]), "n_roi": n_roi, "n_pos": rec.n_pos,
                                "prevalence": rec.n_pos / n_roi,
                                "ap_image": exact_binary_metrics(s_roi, y_roi)["AP"] if rec.n_pos else math.nan}

    def finalize(self) -> EvalResult:
        if self._finalized:
            raise EvalContractError("finalize() called twice")
        n_manifest = len(self.manifest)
        missing = [e.image_id for e in self.manifest if e.image_id not in self._frames]
        if self.n_evaluated != n_manifest or missing:
            raise EvalContractError(f"n_evaluated ({self.n_evaluated}) != len(manifest) ({n_manifest}); "
                                    f"missing e.g. {missing[:5]}")
        self._finalized = True
        frames = [self._frames[e.image_id] for e in self.manifest]
        curves = pixel_curves(self._off, frames)
        thresh_p = (float(self.config.fixed_thresh_p) if self.config.fixed_thresh_p is not None
                    else float(curves.best_f1_threshold))
        try:
            if self._store is not None:
                for f in frames:
                    f.seg = self._segment(*self._store.get(self._index[f.image_id]), thresh_p)
        finally:
            if self._store is not None:
                self._store.close()

        n_pos = sum(f.n_pos for f in frames)
        n_roi = sum(f.n_roi for f in frames)
        metrics: dict[str, float] = {
            "AP": float(curves.area_PRC), "AUROC": float(curves.area_ROC), "FPR95": float(curves.tpr95_fpr),
            "best_f1_pixel": float(curves.best_f1), "thresh_p": thresh_p,
            "thresh_p_is_fixed": float(self.config.fixed_thresh_p is not None),
            "prevalence": n_pos / n_roi, "n_pixels_roi": float(n_roi),
            **aggregate_segments(frames), **recall_by_area(frames),
        }
        if self.config.exact_pixel_metrics:
            ex = exact_binary_metrics(np.concatenate(self._exact_s), np.concatenate(self._exact_y))
            metrics.update({f"{k}_exact": v for k, v in ex.items()})
            self._exact_s.clear()
            self._exact_y.clear()
        per_component = component_rows(frames)
        per_image = []
        for f in frames:
            row = dict(self._rows[f.image_id])
            row.update(n_gt_comp=len(f.seg.sIoU_gt), n_pred_comp=len(f.seg.sIoU_pred),
                       fp_50=int(f.seg["fp_50"]), tp_50=int(f.seg["tp_50"]))
            per_image.append(row)
        undefined = tuple(k for k, v in metrics.items() if isinstance(v, float) and math.isnan(v))
        return EvalResult(config=self.config, thresh_p=thresh_p, n_evaluated=self.n_evaluated,
                          n_manifest=n_manifest, metrics=metrics, undefined_keys=undefined, per_image=per_image,
                          per_component=per_component, frames=frames, source_sha256=self._off.source_sha256)


# --------------------------------------------------------------------------------------
# Paired block bootstrap over sequences
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class BootstrapResult:
    statistic: str
    value_a: float
    value_b: float
    delta: float            # B - A on the full set
    ci_low: float
    ci_high: float
    ci_level: float
    p_delta_le_0: float     # share of replicates with delta <= 0 (one-sided evidence for B > A)
    n_boot: int
    n_valid: int
    n_sequences: int
    seed: int


def paired_block_bootstrap(res_a: EvalResult, res_b: EvalResult, statistic: str, *, n_boot: int = N_BOOT,
                           seed: int = 0, ci_level: float = 0.95) -> BootstrapResult:
    """Resample *sequences* with replacement (all frames of a drawn sequence enter together) and
    apply the same draw to both methods. Thresholds (thresh_p) stay those of the full run."""
    ids_a = [(f.image_id, f.seq_id) for f in res_a.frames]
    if ids_a != [(f.image_id, f.seq_id) for f in res_b.frames]:
        raise EvalContractError("paired bootstrap needs both results on the same manifest (ids and seq_ids)")
    off = load_official()
    blocks: dict[str, list[int]] = {}
    for i, (_, seq) in enumerate(ids_a):
        blocks.setdefault(seq, []).append(i)
    block_list = [np.asarray(v, dtype=np.int64) for v in blocks.values()]
    n_seq = len(block_list)
    rng = np.random.default_rng(seed)
    value_a = compute_statistic(statistic, res_a.frames, off)
    value_b = compute_statistic(statistic, res_b.frames, off)
    deltas = np.full(n_boot, np.nan)
    for r in range(n_boot):
        idx = np.concatenate([block_list[k] for k in rng.integers(0, n_seq, size=n_seq)])
        fa = [res_a.frames[i] for i in idx]
        fb = [res_b.frames[i] for i in idx]
        deltas[r] = compute_statistic(statistic, fb, off) - compute_statistic(statistic, fa, off)
    valid = deltas[np.isfinite(deltas)]
    if valid.size == 0:
        raise ValueError(f"statistic {statistic!r} undefined on every bootstrap replicate")
    alpha = 1.0 - ci_level
    lo, hi = np.quantile(valid, [alpha / 2, 1 - alpha / 2])
    return BootstrapResult(statistic=statistic, value_a=value_a, value_b=value_b, delta=value_b - value_a,
                           ci_low=float(lo), ci_high=float(hi), ci_level=ci_level,
                           p_delta_le_0=float(np.mean(valid <= 0)), n_boot=n_boot, n_valid=int(valid.size),
                           n_sequences=n_seq, seed=seed)


# --------------------------------------------------------------------------------------
# Synthetic self-test
# --------------------------------------------------------------------------------------
class SelfTestError(AssertionError):
    pass


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise SelfTestError(msg)


_H, _W, _VOID_ROWS = 128, 192, 16
_RECTS: Final[tuple[tuple[int, int, int, int], ...]] = (  # (row, col, h, w): areas 64 / 400 / 1600 / 4800
    (24, 8, 8, 8), (24, 40, 20, 20), (24, 90, 40, 40), (60, 8, 60, 80))


def _synthetic(n_seq: int = 6, per_seq: int = 2) -> tuple[list[ManifestEntry], dict[str, np.ndarray]]:
    manifest: list[ManifestEntry] = []
    labels: dict[str, np.ndarray] = {}
    for s in range(n_seq):
        for k in range(per_seq):
            iid = f"syn_s{s}_f{k}"
            lab = np.zeros((_H, _W), dtype=np.uint8)
            lab[:_VOID_ROWS] = LABEL_VOID
            for r, c, h, w in _RECTS:
                dr, dc = (s + k) % 3, (2 * s + k) % 3  # small deterministic jitter, rects stay disjoint
                lab[r + dr:r + dr + h, c + dc:c + dc + w] = LABEL_ANOMALY
            manifest.append(ManifestEntry(iid, f"seq{s}"))
            labels[iid] = lab
    return manifest, labels


def _evaluate(manifest: list[ManifestEntry], labels: dict[str, np.ndarray],
              make_score: Callable[[np.ndarray, np.random.Generator], np.ndarray], seed: int,
              config: EvalConfig | None = None) -> EvalResult:
    rng = np.random.default_rng(seed)
    ev = SMIYCEvaluator(manifest, config or EvalConfig(track="obstacle"))
    for e in manifest:
        ev.add(e.image_id, make_score(labels[e.image_id], rng), labels[e.image_id])
    return ev.finalize()


def _expect_raise(fn: Callable[[], Any], exc: type[BaseException], what: str) -> None:
    try:
        fn()
    except exc:
        return
    raise SelfTestError(f"guard not triggered: {what}")


def run_selftest() -> dict[str, Any]:
    manifest, labels = _synthetic()
    pos = sum(int(np.count_nonzero(v == 1)) for v in labels.values())
    roi = sum(int(np.count_nonzero(v < 255)) for v in labels.values())
    prevalence = pos / roi

    def gt_binary(lab: np.ndarray, _: np.random.Generator) -> np.ndarray:
        return (lab == 1).astype(np.float32)

    def gt_soft(lab: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return (0.1 + 0.8 * (lab == 1) + rng.uniform(0.0, 0.05, lab.shape)).astype(np.float32)

    def noise(lab: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return rng.random(lab.shape, dtype=np.float32)

    def drop_small(lab: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        s = gt_soft(lab, rng)
        comps, n = ndimage.label(lab == 1, np.ones((3, 3), dtype=np.uint8))
        for i in range(1, n + 1):
            m = comps == i
            if np.count_nonzero(m) < 256:
                s[m] = 0.1
        return s

    def realistic(lab: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return (0.6 * (lab == 1) + rng.normal(0.0, 0.25, lab.shape)).astype(np.float32)

    report: dict[str, Any] = {"prevalence": prevalence, "n_frames": len(manifest), "smiyc_commit": SMIYC_COMMIT}

    r = _evaluate(manifest, labels, gt_binary, 0)
    _check(abs(r.metrics["AP"] - 1.0) < 1e-12, f"GT binary: official AP={r.metrics['AP']}")
    _check(abs(r.metrics["AP_exact"] - 1.0) < 1e-12, f"GT binary: exact AP={r.metrics['AP_exact']}")
    _check(r.metrics["FPR95"] == 0.0 and r.metrics["FPR95_exact"] == 0.0, "GT binary: FPR95 != 0")
    _check(abs(r.metrics["AUROC_exact"] - 1.0) < 1e-12, "GT binary: AUROC != 1")
    report["gt_binary"] = {k: r.metrics[k] for k in ("AP", "AP_exact", "FPR95", "AUROC_exact")}

    r = _evaluate(manifest, labels, gt_soft, 1)
    _check(abs(r.metrics["AP"] - 1.0) < 1e-12, f"GT soft: AP={r.metrics['AP']}")
    _check(abs(r.metrics["f1_mean"] - 1.0) < 1e-12, f"GT soft: f1_mean={r.metrics['f1_mean']}")
    _check(r.metrics["fp_per_frame"] == 0.0, "GT soft: fp_per_frame != 0")
    for name, _, _ in AREA_BINS[1:]:
        _check(r.metrics[f"recall_bin_{name}"] == 1.0, f"GT soft: recall_bin_{name}={r.metrics[f'recall_bin_{name}']}")
        _check(r.metrics[f"n_comp_bin_{name}"] == len(manifest), f"GT soft: n_comp_bin_{name}")
    _check("recall_bin_lt50" in r.undefined_keys, "GT soft: empty lt50 bin must be undefined (NaN)")
    _check(len(r.per_image) == len(manifest) and len(r.per_component) == 4 * len(manifest), "GT soft: table sizes")
    report["gt_soft"] = {k: r.metrics[k] for k in ("AP", "f1_mean", "sIoU_gt", "PPV", "fp_per_frame", "thresh_p")}
    res_good = r

    r = _evaluate(manifest, labels, noise, 2)
    _check(abs(r.metrics["AP"] - prevalence) < 0.02, f"noise: AP={r.metrics['AP']:.4f} vs prevalence {prevalence:.4f}")
    _check(abs(r.metrics["AP_exact"] - prevalence) < 0.02, f"noise: exact AP={r.metrics['AP_exact']:.4f}")
    _check(abs(r.metrics["AUROC_exact"] - 0.5) < 0.02, f"noise: AUROC={r.metrics['AUROC_exact']:.4f}")
    report["noise"] = {k: r.metrics[k] for k in ("AP", "AP_exact", "AUROC", "FPR95", "f1_mean")}
    res_noise = r

    r = _evaluate(manifest, labels, drop_small, 3)
    _check(r.metrics["recall_bin_50_256"] == 0.0, f"drop_small: recall 50-256={r.metrics['recall_bin_50_256']}")
    for name in ("256_1024", "1024_4096", "4096_inf"):
        _check(r.metrics[f"recall_bin_{name}"] == 1.0, f"drop_small: recall_bin_{name}")
    report["drop_small"] = {k: r.metrics[k] for k in r.metrics if k.startswith("recall_bin_")}

    r = _evaluate(manifest, labels, realistic, 4, EvalConfig(track="obstacle", spill_dir=tempfile.gettempdir()))
    _check(abs(r.metrics["AP"] - r.metrics["AP_exact"]) < 0.01,
           f"official binned AP {r.metrics['AP']:.4f} vs exact {r.metrics['AP_exact']:.4f}")
    rf = _evaluate(manifest, labels, realistic, 4, EvalConfig(track="obstacle", fixed_thresh_p=r.thresh_p))
    _check(rf.metrics["f1_mean"] == r.metrics["f1_mean"], "fixed threshold == derived threshold must match")
    report["realistic"] = {k: r.metrics[k] for k in ("AP", "AP_exact", "FPR95", "FPR95_exact", "f1_mean")}

    # Guards
    def partial() -> None:
        ev = SMIYCEvaluator(manifest)
        for e in manifest[:-1]:
            ev.add(e.image_id, gt_binary(labels[e.image_id], np.random.default_rng()), labels[e.image_id])
        ev.finalize()

    lab0 = labels[manifest[0].image_id]
    bad_nan = gt_binary(lab0, np.random.default_rng())
    bad_nan[50, 50] = np.nan
    big = gt_binary(lab0, np.random.default_rng()) * 1e6
    _expect_raise(partial, EvalContractError, "n_evaluated != len(manifest)")
    _expect_raise(lambda: SMIYCEvaluator(manifest).add(manifest[0].image_id, bad_nan, lab0), ValueError, "NaN score")
    _expect_raise(lambda: SMIYCEvaluator(manifest).add(manifest[0].image_id, big, lab0), ValueError, "fp16 overflow")
    _expect_raise(lambda: SMIYCEvaluator(manifest).add("not_in_manifest", bad_nan, lab0), EvalContractError,
                  "unknown image id")
    _expect_raise(lambda: SMIYCEvaluator(manifest).add(manifest[0].image_id, bad_nan[:-1], lab0), ValueError,
                  "shape mismatch")
    _expect_raise(lambda: SMIYCEvaluator(manifest).add(manifest[0].image_id, gt_binary(lab0, np.random.default_rng()),
                                                       np.where(lab0 == 1, 2, lab0).astype(np.uint8)),
                  ValueError, "label value 2")
    _expect_raise(lambda: validate_manifest([manifest[0], manifest[0]]), EvalContractError, "duplicate manifest id")

    def twice() -> None:
        ev = SMIYCEvaluator(manifest)
        g = gt_binary(lab0, np.random.default_rng())
        ev.add(manifest[0].image_id, g, lab0)
        ev.add(manifest[0].image_id, g, lab0)

    _expect_raise(twice, EvalContractError, "image evaluated twice")
    report["guards"] = "ok"

    # Paired block bootstrap (2000 replicates over 6 sequences)
    b_f1 = paired_block_bootstrap(res_noise, res_good, "f1_mean", n_boot=N_BOOT, seed=0)
    b_ap = paired_block_bootstrap(res_noise, res_good, "AP", n_boot=N_BOOT, seed=0)
    b_00 = paired_block_bootstrap(res_good, res_good, "f1_mean", n_boot=N_BOOT, seed=0)
    b_rep = paired_block_bootstrap(res_noise, res_good, "AP", n_boot=N_BOOT, seed=0)
    _check(b_f1.ci_low > 0 and b_ap.ci_low > 0, f"bootstrap: CI should exclude 0 ({b_f1}, {b_ap})")
    _check(b_00.delta == 0 and b_00.ci_low == 0 and b_00.ci_high == 0, "bootstrap: A vs A must give 0")
    _check(b_rep == b_ap, "bootstrap: not deterministic for a fixed seed")
    _check(b_f1.n_sequences == 6 and b_f1.n_valid == N_BOOT, "bootstrap: blocks / replicate count")
    report["bootstrap"] = {"f1_mean": [b_f1.delta, b_f1.ci_low, b_f1.ci_high],
                           "AP": [b_ap.delta, b_ap.ci_low, b_ap.ci_high], "n_boot": N_BOOT}
    report["ok"] = True
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="synthetic correctness checks (CPU only)")
    sub.add_parser("sources", help="pinned official SMIYC sources")
    args = ap.parse_args(argv)
    if args.cmd == "selftest":
        print(json.dumps(run_selftest(), indent=2, default=float))
        return 0
    off = load_official()
    print(json.dumps({"smiyc_root": str(SMIYC_ROOT), "commit": SMIYC_COMMIT,
                      "sources": {rel: {"sha256": off.source_sha256[rel], "functions": list(q)}
                                  for rel, (_, q) in PINNED_SOURCES.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
