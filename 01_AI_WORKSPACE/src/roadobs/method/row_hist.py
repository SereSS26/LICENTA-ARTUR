"""METHOD tau-LR / data capture for ``g(s, tau)``: per-image-row, class-conditional histograms of the llr.

Why: the compact frame records (``roadobs.frame_records``) keep one threshold-independent pixel histogram per frame
(``bc``) and component results on a threshold grid. Neither says *where in the image* a pixel lies, so they cannot
fit or evaluate a calibration conditioned on the token footprint ``tau(v; z)``, which depends on the image row
``v`` (``roadobs.method.tau``: ``tau = z * C_H * (v - v_h_hat) / 14``). AGENTS.md section 1.3 forbids score maps on
disk. A per-row histogram of the scores, split by GT class, is the sufficient statistic for any per-pixel model
``g(s, tau(v))`` whose ``tau`` depends only on the row: log-loss, balanced logistic fits, reliability, FPR / TPR of
``g >= t`` per tau-bin. ``v_h_hat`` (hence ``tau``) is computed offline from any road mask (the predicted 1-bit
masks of the z = 1 run, the GT road, or another scale), so nothing about ``tau`` is frozen at capture time.

Definition (one frame):

* score: the native-resolution llr cast to float16 exactly like ``frame_records.make_record`` (the official
  ``Evaluation.save_output`` cast); every value must be finite after the cast;
* classes: ``label == 0`` (road, the inlier / negative class) and ``label == 1`` (obstacle, positive); void
  (``label == 255``) is not counted. Per class the totals equal the record's ``bc.num_neg`` / ``bc.num_pos``;
* bins: ``b = 0`` for ``s < S_LO``; ``b = 1 + floor((s - S_LO) / S_STEP)`` for ``S_LO <= s < S_HI``;
  ``b = N_BINS + 1`` for ``s >= S_HI``. ``S_STEP = 1/8``, so every stored threshold of the D1 grid
  (``-12 .. +4`` step ``1/4``) is a bin edge and ``#{s >= t}`` per row is exact for those ``t``. The arithmetic is
  exact: a float16 value plus an integer ``S_LO`` times 8 is an exact float64;
* storage: sparse ``(frame, row, bin, count)`` per class (rows are native image rows ``0 .. H-1``).

A shard of frames is one ``.npz`` (``np.savez_compressed``) with a ``content_sha256`` over the meta JSON and every
array (dtype, shape, bytes, fixed order); ``load`` recomputes it and the per-frame class totals.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

ROW_HIST_FORMAT: Final[str] = "roadobs.row_hist/v1"
S_LO: Final[float] = -40.0     # observed DEV-synth llr range: -37.75 .. +27.75 (records' score_roi, z_low and z=1)
S_HI: Final[float] = 32.0
S_STEP: Final[float] = 0.125
N_BINS: Final[int] = int(round((S_HI - S_LO) / S_STEP))   # 576 interior bins; +2 for under/overflow
N_BINS_ALL: Final[int] = N_BINS + 2
CLASSES: Final[tuple[int, ...]] = (0, 1)                   # 0 = road (negative), 1 = obstacle (positive)
_ARRAY_KEYS: Final[tuple[str, ...]] = ("frame", "row", "bin", "count")


def bin_index(s: np.ndarray) -> np.ndarray:
    """Stored bin index (int64) of float16-representable scores ``s`` (any float dtype, values must be finite)."""
    x = np.asarray(s, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("non-finite score in bin_index")
    k = np.floor((x - S_LO) / S_STEP).astype(np.int64) + 1
    return np.clip(k, 0, N_BINS + 1)


def bin_lower_edge(b: np.ndarray | int) -> np.ndarray:
    """Lower edge of stored bin ``b`` (``-inf`` for the underflow bin)."""
    b = np.asarray(b, dtype=np.int64)
    return np.where(b == 0, -np.inf, S_LO + (b - 1) * S_STEP)


def threshold_bin(t: float) -> int:
    """First stored bin whose scores are all ``>= t``; raises unless ``t`` is an interior bin edge."""
    k = (float(t) - S_LO) / S_STEP
    if not (k == round(k) and 0 <= k <= N_BINS):
        raise ValueError(f"threshold {t} is not a bin edge of the row histogram")
    return int(round(k)) + 1


def fp16_scores(score: np.ndarray) -> np.ndarray:
    """The float16 cast of ``frame_records.make_record`` (overflow -> inf, rejected)."""
    with np.errstate(over="ignore"):
        s16 = np.asarray(score).astype(np.float16)
    if not np.isfinite(s16).all():
        raise ValueError("non-finite anomaly score (raw or after the float16 cast)")
    return s16


def frame_row_hist(score: np.ndarray, label: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """``{class: (row int64, bin int64, count int64)}`` sorted by (row, bin), zero cells omitted."""
    score = np.asarray(score)
    label = np.asarray(label)
    if score.ndim != 2 or label.shape != score.shape:
        raise ValueError(f"score {score.shape} / label {label.shape} must be equal 2-D shapes")
    if not np.all((label == 0) | (label == 1) | (label == 255)):
        raise ValueError("label values must be in {0, 1, 255}")
    s16 = fp16_scores(score)
    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for c in CLASSES:
        rows, cols = np.nonzero(label == c)
        key = rows.astype(np.int64) * N_BINS_ALL + bin_index(s16[rows, cols])
        u, cnt = np.unique(key, return_counts=True)
        out[c] = (u // N_BINS_ALL, u % N_BINS_ALL, cnt.astype(np.int64))
    return out


def _content_sha256(meta: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h.update(f"|{name}|{a.dtype.str}|{a.shape}|".encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class RowHistAccumulator:
    """Collects ``frame_row_hist`` of consecutive frames; ``save`` writes one ``.npz``."""

    def __init__(self) -> None:
        self.image_ids: list[str] = []
        self.seq_ids: list[str] = []
        self.hw: list[tuple[int, int]] = []
        self.totals: list[tuple[int, int]] = []
        self._parts: dict[int, list[tuple[np.ndarray, ...]]] = {c: [] for c in CLASSES}

    def add(self, image_id: str, seq_id: str, score: np.ndarray, label: np.ndarray, *,
            n_neg: int | None = None, n_pos: int | None = None) -> dict[str, int]:
        """Histogram one frame; ``n_neg`` / ``n_pos`` (the record's ``bc``) are asserted equal to the class totals."""
        if image_id in self.image_ids:
            raise ValueError(f"{image_id} added twice")
        hist = frame_row_hist(score, label)
        tot = (int(hist[0][2].sum()), int(hist[1][2].sum()))
        if n_neg is not None and tot[0] != int(n_neg):
            raise AssertionError(f"{image_id}: road total {tot[0]} != bc.num_neg {n_neg}")
        if n_pos is not None and tot[1] != int(n_pos):
            raise AssertionError(f"{image_id}: obstacle total {tot[1]} != bc.num_pos {n_pos}")
        f = len(self.image_ids)
        for c in CLASSES:
            r, b, n = hist[c]
            self._parts[c].append((np.full(r.shape, f, np.int64), r, b, n))
        self.image_ids.append(str(image_id))
        self.seq_ids.append(str(seq_id))
        self.hw.append((int(score.shape[0]), int(score.shape[1])))
        self.totals.append(tot)
        under = sum(int(hist[c][2][hist[c][1] == 0].sum()) for c in CLASSES)
        over = sum(int(hist[c][2][hist[c][1] == N_BINS + 1].sum()) for c in CLASSES)
        return {"n_road": tot[0], "n_obstacle": tot[1], "n_cells": int(sum(hist[c][0].size for c in CLASSES)),
                "n_underflow": under, "n_overflow": over}

    def arrays(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "image_ids": np.asarray(self.image_ids, dtype=np.str_),
            "seq_ids": np.asarray(self.seq_ids, dtype=np.str_),
            "hw": np.asarray(self.hw, dtype=np.int32).reshape(-1, 2),
            "totals": np.asarray(self.totals, dtype=np.int64).reshape(-1, 2),
        }
        dtypes = {"frame": np.uint32, "row": np.uint16, "bin": np.uint16, "count": np.uint32}
        for c in CLASSES:
            parts = self._parts[c]
            for j, k in enumerate(_ARRAY_KEYS):
                a = np.concatenate([p[j] for p in parts]) if parts else np.zeros(0, np.int64)
                if a.size and (a.min() < 0 or a.max() > np.iinfo(dtypes[k]).max):
                    raise OverflowError(f"class {c} {k} out of {dtypes[k].__name__} range")
                out[f"c{c}_{k}"] = a.astype(dtypes[k])
        return out

    def save(self, path: str | Path, meta: Mapping[str, Any]) -> dict[str, Any]:
        """Write ``path`` (.npz); returns ``{path, file_sha256, content_sha256, n_frames, n_cells, format, bins}``."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        full_meta = {**dict(meta), **bin_spec()}
        arrays = self.arrays()
        content = _content_sha256(full_meta, arrays)
        tmp = p.with_name(p.name + ".tmp.npz")
        np.savez_compressed(tmp, meta_json=np.asarray(json.dumps(full_meta, sort_keys=True)),
                            content_sha256=np.asarray(content), **arrays)
        tmp.replace(p)
        n_cells = int(sum(arrays[f"c{c}_count"].size for c in CLASSES))
        return {"path": str(p), "file_sha256": sha256_file(p), "content_sha256": content,
                "n_frames": len(self.image_ids), "n_cells": n_cells, **bin_spec()}


def bin_spec() -> dict[str, Any]:
    return {"format": ROW_HIST_FORMAT, "s_lo": S_LO, "s_hi": S_HI, "s_step": S_STEP, "n_bins": N_BINS,
            "classes": {"0": "road (label 0)", "1": "obstacle (label 1)"}, "score_cast": "float16"}


@dataclass(frozen=True)
class RowHist:
    meta: dict[str, Any]
    content_sha256: str
    image_ids: list[str]
    seq_ids: list[str]
    hw: np.ndarray            # (F, 2)
    totals: np.ndarray        # (F, 2): road, obstacle pixel counts
    cells: dict[int, dict[str, np.ndarray]]   # class -> {frame, row, bin, count} (int64)

    def frame_dense(self, f: int, c: int) -> np.ndarray:
        """``(H, N_BINS_ALL)`` int64 counts of class ``c`` in frame ``f``."""
        d = self.cells[c]
        sel = d["frame"] == f
        out = np.zeros((int(self.hw[f, 0]), N_BINS_ALL), np.int64)
        np.add.at(out, (d["row"][sel], d["bin"][sel]), d["count"][sel])
        return out


def load(path: str | Path, *, expect_content_sha256: str | None = None) -> RowHist:
    """Read and verify a row-histogram shard (content hash, format, bin spec, per-frame totals, bounds)."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        stored = str(z["content_sha256"])
        arrays = {k: z[k] for k in z.files if k not in ("meta_json", "content_sha256")}
    if meta.get("format") != ROW_HIST_FORMAT:
        raise ValueError(f"{path}: format {meta.get('format')!r} != {ROW_HIST_FORMAT}")
    for k, v in bin_spec().items():
        if meta.get(k) != v:
            raise ValueError(f"{path}: bin spec {k}={meta.get(k)!r} != {v!r}")
    content = _content_sha256(meta, arrays)
    if content != stored:
        raise ValueError(f"{path}: content sha256 {content} != stored {stored}")
    if expect_content_sha256 is not None and content != expect_content_sha256:
        raise ValueError(f"{path}: content sha256 {content} != expected {expect_content_sha256}")
    n = int(arrays["image_ids"].shape[0])
    hw = arrays["hw"].astype(np.int64)
    totals = arrays["totals"].astype(np.int64)
    cells: dict[int, dict[str, np.ndarray]] = {}
    for c in CLASSES:
        d = {k: arrays[f"c{c}_{k}"].astype(np.int64) for k in _ARRAY_KEYS}
        if d["frame"].size and (d["frame"].max() >= n or (d["row"] >= hw[d["frame"], 0]).any()
                                or d["bin"].max() >= N_BINS_ALL or d["count"].min() <= 0):
            raise ValueError(f"{path}: class {c} cells out of range")
        sums = np.bincount(d["frame"], weights=d["count"], minlength=n).astype(np.int64)
        if not np.array_equal(sums, totals[:, c]):
            raise ValueError(f"{path}: class {c} cell sums != stored totals")
        cells[c] = d
    return RowHist(meta=meta, content_sha256=content, image_ids=[str(x) for x in arrays["image_ids"]],
                   seq_ids=[str(x) for x in arrays["seq_ids"]], hw=hw, totals=totals, cells=cells)


# --------------------------------------------------------------------------------------
# self-test (CPU, synthetic)
# --------------------------------------------------------------------------------------
def _brute_row_counts_ge(score: np.ndarray, label: np.ndarray, c: int, t: float) -> np.ndarray:
    s16 = fp16_scores(score).astype(np.float64)
    return ((label == c) & (s16 >= t)).sum(axis=1).astype(np.int64)


def self_test(tmp_dir: str | Path | None = None) -> dict[str, Any]:
    """Synthetic checks; returns ``{"ok", "n_checks", "n_pass", "checks"}``. Raises nothing."""
    import tempfile

    checks: dict[str, bool] = {}
    rng = np.random.default_rng(20261215)

    # bin arithmetic on float16 edge values
    edges = np.array([S_LO, S_LO + S_STEP, -12.0, -4.5, 0.0, 4.0, S_HI - S_STEP], dtype=np.float16)
    below = np.nextafter(edges, np.float16(-np.inf))
    checks["edge_values_open_above"] = bool(np.array_equal(bin_index(edges), threshold_bin_vec(edges)))
    checks["just_below_edge_previous_bin"] = bool(np.array_equal(bin_index(below), threshold_bin_vec(edges) - 1))
    checks["under_overflow"] = (int(bin_index(np.array([-1e4]))[0]) == 0 and int(bin_index(np.array([S_HI]))[0])
                                == N_BINS + 1 and int(bin_index(np.array([np.float16(65504)]))[0]) == N_BINS + 1)
    checks["grid_thresholds_are_edges"] = all(isinstance(threshold_bin(-12.0 + 0.25 * k), int) for k in range(65))
    try:
        threshold_bin(-4.507985884464753)
        checks["non_edge_threshold_raises"] = False
    except ValueError:
        checks["non_edge_threshold_raises"] = True
    checks["lower_edge_roundtrip"] = bool(np.all(bin_index(bin_lower_edge(np.arange(1, N_BINS + 2)))
                                                 == np.arange(1, N_BINS + 2)))

    # synthetic frames: road / obstacle / void, scores with float16 rounding and out-of-range tails
    H, W = 64, 96
    frames = []
    for i in range(4):
        lbl = np.full((H, W), 255, np.uint8)
        lbl[20 + i:, :] = 0
        lbl[40:48, 30 + 5 * i:44 + 5 * i] = 1
        sc = rng.normal(-8.0, 6.0, (H, W)).astype(np.float32)
        sc[lbl == 1] += 10.0
        # road-pixel underflow / overflow; void pixel (row 0) out of range must not be counted; exact grid edge;
        # a float32 just below 4.0 that the float16 cast rounds up to 4.0 (counted as >= 4, like the evaluator)
        sc[60, 0], sc[63, 95], sc[0, 0] = -100.0, 100.0, -1e3
        sc[30, 3], sc[50, 7] = -12.0, np.float32(4.0) - np.float32(1e-4)
        frames.append((f"img{i}", f"seq{i // 2}", sc, lbl))
    acc = RowHistAccumulator()
    stats = [acc.add(iid, sid, sc, lbl, n_neg=int((lbl == 0).sum()), n_pos=int((lbl == 1).sum()))
             for iid, sid, sc, lbl in frames]
    checks["under_overflow_counted"] = sum(s["n_underflow"] for s in stats) >= 1 and sum(
        s["n_overflow"] for s in stats) >= 1
    try:
        acc.add("img0", "seq0", frames[0][2], frames[0][3])
        checks["duplicate_frame_raises"] = False
    except ValueError:
        checks["duplicate_frame_raises"] = True
    try:
        RowHistAccumulator().add("x", "s", frames[0][2], frames[0][3], n_neg=int((frames[0][3] == 0).sum()) + 1)
        checks["total_mismatch_raises"] = False
    except AssertionError:
        checks["total_mismatch_raises"] = True
    bad = frames[0][2].copy()
    bad[5, 5] = np.nan
    try:
        frame_row_hist(bad, frames[0][3])
        checks["nan_raises"] = False
    except ValueError:
        checks["nan_raises"] = True
    big = frames[0][2].copy()
    big[25, 5] = 1e6                       # finite float32, inf after the float16 cast (make_record rejects it too)
    try:
        frame_row_hist(big, frames[0][3])
        checks["fp16_overflow_raises"] = False
    except ValueError:
        checks["fp16_overflow_raises"] = True

    with tempfile.TemporaryDirectory(dir=tmp_dir) as td:
        meta = {"tag": "selftest", "z": 1.0}
        info = acc.save(Path(td) / "rh.npz", meta)
        rh = load(Path(td) / "rh.npz", expect_content_sha256=info["content_sha256"])
        # exact per-row tail counts at every D1 grid threshold, both classes, every frame
        ok = True
        for f, (_, _, sc, lbl) in enumerate(frames):
            for c in CLASSES:
                dense = rh.frame_dense(f, c)
                tail = np.cumsum(dense[:, ::-1], axis=1)[:, ::-1]       # tail[:, b] = #{bin >= b}
                for k in range(65):
                    t = -12.0 + 0.25 * k
                    ok &= bool(np.array_equal(tail[:, threshold_bin(t)], _brute_row_counts_ge(sc, lbl, c, t)))
                ok &= bool(np.array_equal(dense.sum(axis=1), (lbl == c).sum(axis=1)))
        checks["row_tail_counts_exact_on_grid"] = ok
        checks["void_not_counted"] = int(rh.totals.sum()) == int(sum(((lbl != 255).sum()) for *_, lbl in frames))
        checks["ids_roundtrip"] = rh.image_ids == [f[0] for f in frames] and rh.seq_ids == [f[1] for f in frames]
        acc2 = RowHistAccumulator()
        for iid, sid, sc, lbl in frames:
            acc2.add(iid, sid, sc, lbl)
        info2 = acc2.save(Path(td) / "rh2.npz", meta)
        checks["content_sha_deterministic"] = info2["content_sha256"] == info["content_sha256"]
        # tamper: change one count -> stored totals / content hash mismatch must be detected
        with np.load(Path(td) / "rh.npz", allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}
        arr["c0_count"] = arr["c0_count"].copy()
        arr["c0_count"][0] += 1
        np.savez_compressed(Path(td) / "tampered.npz", **arr)
        try:
            load(Path(td) / "tampered.npz")
            checks["tamper_detected"] = False
        except ValueError:
            checks["tamper_detected"] = True
        try:
            load(Path(td) / "rh.npz", expect_content_sha256="0" * 64)
            checks["expected_sha_enforced"] = False
        except ValueError:
            checks["expected_sha_enforced"] = True
    return {"ok": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()), "checks": checks}


def threshold_bin_vec(edges: np.ndarray) -> np.ndarray:
    return np.asarray([threshold_bin(float(e)) for e in edges], dtype=np.int64)


def summarize(infos: Sequence[Mapping[str, int]]) -> dict[str, int]:
    """Aggregate per-frame ``RowHistAccumulator.add`` stats (for worker logs)."""
    keys = ("n_road", "n_obstacle", "n_cells", "n_underflow", "n_overflow")
    return {k: int(sum(int(i[k]) for i in infos)) for k in keys}


if __name__ == "__main__":  # pragma: no cover
    res = self_test()
    print(json.dumps(res, indent=1))
    raise SystemExit(0 if res["ok"] else 1)
