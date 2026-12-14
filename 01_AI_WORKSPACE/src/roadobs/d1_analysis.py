"""PREREG §D1 (v2) decision statistics on compact frame records. CPU only; committed BEFORE any D1 data exists.

Inputs
------
* ``Baseline``: the D0 run of UEM D-D at its best pixel-F1 threshold ``t*`` (Forge ``m4n7g7dw``, hash-pinned JSON):
  every GT component (``image_id``, ``comp_idx``, ``area_px``, ``sIoU``) and ``fp_mean`` (sum over frames of the
  false-positive segment counts, averaged over the 11 official sIoU thresholds).
* ``RunTable``: a merged zoom run (``roadobs.frame_records`` records on the stored grid), re-indexed onto the
  baseline's component order (same GT instancing: the label is native resolution, so the key set and the areas
  must agree exactly, which is checked).

Definitions (proposal v2 in ``coord/HANDOFF/2026-12-14-claude-iter10.md``; ``protocol/PREREG.md`` is authoritative)
----------------------------------------------------------------------------------------------------------------
* small components: official area bins ``50_256`` and ``256_1024`` (50 <= area < 1024 px); detected <=> sIoU >= 0.5.
* ``M`` = small components the baseline misses at ``t*`` (D0: 114); ``H`` = small components it detects (D0: 82).
* ``t_eq(run)`` = smallest grid threshold ``t`` such that ``fp_per_frame(run, t') <= fp0`` for EVERY grid
  ``t' >= t``; ``fp0`` = baseline ``fp_per_frame`` at ``t*``. Compared on integer sums (exact): ``sum_f sum_k fp``.
  If even the top of the grid exceeds ``fp0`` the run is infeasible and ``R_rec := 0`` (conservative).
* ``R_rec = |{m in M : detected at t_eq}| / |M|`` (the only D1 band statistic);
  ``L_lost = |{h in H : missed at t_eq}| / |H|``; ``DR_small = detected small / all small`` (baseline 82/196).
* Selector-oracle: ``delta = DR_small(selector at its t_eq) - DR_small(baseline at t*)``.
* Verdict: ``R_rec < 0.10`` STOP; ``0.10 <= R_rec < 0.25`` SLAB; ``R_rec >= 0.25`` and selector ``delta >= +0.08``
  with bootstrap CI95 lower bound > 0: GO; ``R_rec >= 0.25`` otherwise: SLAB (A-lite, rule §7 of the v2 proposal);
  no selector run yet: ``PENDING_SELECTOR``.

Uncertainty
-----------
Paired sequence-block bootstrap, 2000 draws, seed 0, with exactly the draws of
``eval/smiyc_wrapper.paired_block_bootstrap`` (blocks = sequences in manifest order of first appearance,
``rng.integers(0, n_seq, size=n_seq)`` per replicate; a frame enters as many times as its sequence is drawn).
* primary (``fixed``): thresholds fixed on the full run (``t*`` for the baseline, ``t_eq`` per run), as in
  ``paired_block_bootstrap``; this CI does NOT include the uncertainty of choosing ``t_eq``;
* sensitivity (``reselect``, needs the z = 1 grid run for per-frame baseline FPs at ``t*``): ``t_eq`` is re-chosen
  inside every replicate against that replicate's ``fp0``, so threshold-selection uncertainty is included.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

SMALL_BINS: Final[tuple[str, ...]] = ("50_256", "256_1024")
DETECT_SIOU: Final[float] = 0.5
R_REC_GO, R_REC_STOP, DELTA_GO = 0.25, 0.10, 0.08     # round-2 table (coord/COUNCIL/round-2-claude-opus-xhigh.md:91)
N_BOOT, SEED, CI_LEVEL = 2000, 0, 0.95
N_SIOU: Final[int] = 11                               # official sIoU thresholds 0.25 .. 0.75


def _sw() -> Any:
    import smiyc_wrapper as sw  # eval/ on sys.path (frozen, SHA-256 verified)

    return sw


# --------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Baseline:
    image_ids: list[str]               # manifest order
    seq_ids: list[str]                 # per frame
    comp_keys: list[tuple[str, int]]   # (image_id, comp_idx), canonical component order
    comp_frame: np.ndarray             # [n_comp] frame index
    area: np.ndarray                   # [n_comp] native area (px)
    hit: np.ndarray                    # [n_comp] bool, sIoU >= 0.5 at t*
    small: np.ndarray                  # [n_comp] bool, 50 <= area < 1024
    fp_sum0: int                       # sum_f sum_k fp_k at t*  (fp0 = fp_sum0 / (11 * n_frames))
    t_star: float

    @property
    def miss_small(self) -> np.ndarray:
        return self.small & ~self.hit

    @property
    def hit_small(self) -> np.ndarray:
        return self.small & self.hit

    @property
    def fp0(self) -> float:
        return self.fp_sum0 / N_SIOU / len(self.image_ids)


def baseline_from_d0(d0: Mapping[str, Any], items: Sequence[Mapping[str, Any]]) -> Baseline:
    """Baseline from a finished evaluation JSON (``eval_uem_dd.py`` layout) on the manifest ``items``."""
    sw = _sw()
    ids = [it["image_id"] for it in items]
    if [r["image_id"] for r in d0["per_image"]] != ids or not (d0["n_evaluated"] == d0["n_manifest"] == len(ids)):
        raise AssertionError("D0 per_image does not cover the manifest exactly, in order")
    fidx = {i: k for k, i in enumerate(ids)}
    comps = sorted(d0["per_component"], key=lambda c: (fidx[c["image_id"]], c["comp_idx"]))
    keys = [(c["image_id"], int(c["comp_idx"])) for c in comps]
    if len(set(keys)) != len(keys):
        raise AssertionError("duplicate component keys in D0")
    area = np.asarray([int(c["area_px"]) for c in comps], dtype=np.int64)
    if any(sw.area_bin(float(a)) != c["area_bin"] for a, c in zip(area, comps, strict=True)):
        raise AssertionError("D0 area_bin disagrees with eval/smiyc_wrapper.area_bin")
    hit = np.asarray([float(c["sIoU"]) >= DETECT_SIOU for c in comps])
    if int(hit.sum()) != int(d0["metrics"]["tp_50"]):
        raise AssertionError("D0 component rows do not reproduce tp_50")
    fp_sum_f = float(d0["metrics"]["fp_mean"]) * N_SIOU
    fp_sum0 = int(round(fp_sum_f))
    if abs(fp_sum_f - fp_sum0) > 1e-6:
        raise AssertionError(f"fp_mean * 11 = {fp_sum_f} is not an integer count")
    return Baseline(image_ids=ids, seq_ids=[it["seq_id"] for it in items], comp_keys=keys,
                    comp_frame=np.asarray([fidx[k[0]] for k in keys], dtype=np.int64), area=area, hit=hit,
                    small=np.asarray([c["area_bin"] in SMALL_BINS for c in comps]), fp_sum0=fp_sum0,
                    t_star=float(d0["metrics"]["thresh_p"]))


@dataclass(frozen=True)
class RunTable:
    name: str
    z: float
    thresholds: list[float]            # stored thresholds (grid + possibly t*)
    grid_idx: list[int]                # indices of the PREREG grid G in ascending threshold order (t* excluded)
    t_star_index: int
    fp_sum: np.ndarray                 # [n_frames, n_thr] int: sum_k fp_k per frame and stored threshold
    siou: np.ndarray                   # [n_comp, n_thr] in the baseline's component order


def run_table(records: Sequence[Mapping[str, Any]], thresholds: Sequence[float], t_star_index: int,
              base: Baseline, *, name: str, z: float, grid: Sequence[float]) -> RunTable:
    if [r["image_id"] for r in records] != base.image_ids:
        raise AssertionError(f"{name}: records are not the baseline manifest in order")
    n_thr = len(thresholds)
    grid_set = {float(g) for g in grid}
    grid_idx = sorted((i for i, t in enumerate(thresholds) if float(t) in grid_set and i != t_star_index),
                      key=lambda i: thresholds[i])
    if len(grid_idx) != len(grid_set):
        raise AssertionError(f"{name}: stored thresholds do not contain the PREREG grid")
    fp_sum = np.asarray([[sum(int(v) for v in r["seg"][i]["fp"]) for i in range(n_thr)] for r in records],
                        dtype=np.int64)
    pos: dict[tuple[str, int], int] = {k: j for j, k in enumerate(base.comp_keys)}
    siou = np.full((len(base.comp_keys), n_thr), np.nan)
    seen = 0
    for r in records:
        for j, a in enumerate(r["size_gt"]):
            k = (r["image_id"], j)
            if k not in pos:
                raise AssertionError(f"{name}: component {k} not in the baseline")
            if int(a) != int(base.area[pos[k]]):
                raise AssertionError(f"{name}: area of {k} is {a}, baseline {int(base.area[pos[k]])}")
            seen += 1
            for i in range(n_thr):
                siou[pos[k], i] = float(r["seg"][i]["sIoU_gt"][j])
    if seen != len(base.comp_keys) or not np.isfinite(siou).all():
        raise AssertionError(f"{name}: {seen} components, baseline has {len(base.comp_keys)}")
    return RunTable(name=name, z=z, thresholds=[float(t) for t in thresholds], grid_idx=grid_idx,
                    t_star_index=t_star_index, fp_sum=fp_sum, siou=siou)


# --------------------------------------------------------------------------------------
# threshold rule and statistics
# --------------------------------------------------------------------------------------
def t_eq_index(fp_sum_total: np.ndarray, grid_idx: Sequence[int], cap: float) -> int | None:
    """Smallest grid threshold whose suffix (all larger grid thresholds) keeps ``fp_sum <= cap``; None if infeasible."""
    ok = [bool(fp_sum_total[i] <= cap) for i in grid_idx]
    j = len(ok)
    while j > 0 and ok[j - 1]:
        j -= 1
    return None if j == len(ok) else grid_idx[j]


def t_eq_index_batch(fp_sum_total: np.ndarray, grid_idx: Sequence[int], cap: np.ndarray) -> np.ndarray:
    """Vectorised ``t_eq_index`` over replicates: ``fp_sum_total`` [B, n_thr], ``cap`` [B]; -1 = infeasible."""
    gi = np.asarray(grid_idx, dtype=np.int64)
    ok = fp_sum_total[:, gi] <= cap[:, None]
    suffix_ok = np.flip(np.cumprod(np.flip(ok, axis=1), axis=1), axis=1).astype(bool)
    first = np.argmax(suffix_ok, axis=1)
    return np.where(suffix_ok[:, -1], gi[first], -1)


def _ratio(w: np.ndarray, num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Weighted ratio sum(w * num * den) / sum(w * den) per replicate row (NaN when the denominator is 0)."""
    d = (w * den).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, (w * (num & den)).sum(axis=-1) / np.where(d > 0, d, 1), np.nan)


def stats_at(base: Baseline, det: np.ndarray | None, w: np.ndarray) -> dict[str, np.ndarray]:
    """R_rec / L_lost / DR_small for detections ``det`` ([.., n_comp] bool, None = infeasible) and component
    weights ``w`` ([.., n_comp]); infeasible: R_rec = 0 by convention, the others NaN."""
    shape = w.shape[:-1]
    if det is None:
        nan = np.full(shape, np.nan)
        return {"R_rec": np.zeros(shape), "L_lost": nan, "DR_small": nan.copy()}
    return {"R_rec": _ratio(w, det, base.miss_small), "L_lost": _ratio(w, ~det, base.hit_small),
            "DR_small": _ratio(w, det, base.small)}


def block_weights(seq_ids: Sequence[str], n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """[n_boot, n_frames] multiplicities, replicate by replicate identical to ``paired_block_bootstrap``."""
    blocks: dict[str, list[int]] = {}
    for i, s in enumerate(seq_ids):
        blocks.setdefault(s, []).append(i)
    block_list = list(blocks.values())
    n_seq = len(block_list)
    rng = np.random.default_rng(seed)
    w = np.zeros((n_boot, len(seq_ids)), dtype=np.float64)
    for r in range(n_boot):
        counts = np.bincount(rng.integers(0, n_seq, size=n_seq), minlength=n_seq)
        for k, c in enumerate(counts):
            if c:
                w[r, block_list[k]] = c
    return w


def _ci(x: np.ndarray) -> dict[str, Any]:
    v = x[np.isfinite(x)]
    if v.size == 0:
        return {"ci95": [math.nan, math.nan], "n_valid": 0}
    a = 1.0 - CI_LEVEL
    lo, hi = np.quantile(v, [a / 2, 1 - a / 2])
    return {"ci95": [float(lo), float(hi)], "n_valid": int(v.size), "p_le_0": float(np.mean(v <= 0))}


def verdict(r_rec: float, delta: float | None, delta_ci_low: float | None) -> str:
    if r_rec < R_REC_STOP:
        return "STOP"
    if r_rec < R_REC_GO:
        return "SLAB"
    if delta is None:
        return "PENDING_SELECTOR"
    return "GO" if (delta >= DELTA_GO and delta_ci_low is not None and delta_ci_low > 0) else "SLAB"


def analyze(base: Baseline, runs: Sequence[RunTable], *, primary: str, selector: RunTable | None = None,
            z1: RunTable | None = None, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Full-data point estimates + paired block bootstrap (``fixed`` and, with ``z1``, ``reselect``)."""
    all_runs = [*runs, *([selector] if selector is not None else [])]
    names = [r.name for r in all_runs]
    if len(set(names)) != len(names) or primary not in names:
        raise ValueError(f"run names {names} must be unique and contain primary {primary!r}")
    n_frames = len(base.image_ids)
    ones_c = np.ones(len(base.comp_keys))
    base_stats = {k: float(v) for k, v in stats_at(base, base.hit, ones_c).items()}
    out: dict[str, Any] = {
        "baseline": {"t_star": base.t_star, "fp_sum0": base.fp_sum0, "fp0": base.fp0, "n_frames": n_frames,
                     "n_small": int(base.small.sum()), "n_M": int(base.miss_small.sum()),
                     "n_H": int(base.hit_small.sum()), "DR_small": base_stats["DR_small"]},
        "runs": {}, "bootstrap": {"n_boot": n_boot, "seed": seed, "n_sequences": len(dict.fromkeys(base.seq_ids)),
                                  "block_order": "manifest order of first appearance (= paired_block_bootstrap)"},
    }
    teq: dict[str, int | None] = {}
    for r in all_runs:
        tot = r.fp_sum.sum(axis=0)
        i = t_eq_index(tot, r.grid_idx, base.fp_sum0)
        teq[r.name] = i
        det = None if i is None else r.siou[:, i] >= DETECT_SIOU
        s = {k: float(v) for k, v in stats_at(base, det, ones_c).items()}
        out["runs"][r.name] = {
            "z": r.z, "feasible": i is not None, "t_eq_index": i, "t_eq": None if i is None else r.thresholds[i],
            "fp_sum_at_t_eq": None if i is None else int(tot[i]),
            "fp_per_frame_at_t_eq": None if i is None else float(tot[i]) / N_SIOU / n_frames,
            "fp_per_frame_at_grid_top": float(tot[r.grid_idx[-1]]) / N_SIOU / n_frames,
            **s, "delta_DR_small": s["DR_small"] - base_stats["DR_small"],
            "n_M_recovered": None if det is None else int((det & base.miss_small).sum()),
            "n_H_lost": None if det is None else int((~det & base.hit_small).sum()),
            "n_small_detected": None if det is None else int((det & base.small).sum()),
        }

    # ---- bootstrap: thresholds fixed on the full data (primary, as paired_block_bootstrap)
    wf = block_weights(base.seq_ids, n_boot, seed)
    wc = wf[:, base.comp_frame]
    b_base = stats_at(base, np.broadcast_to(base.hit, wc.shape), wc)
    fixed: dict[str, Any] = {"baseline_DR_small": _ci(b_base["DR_small"])}
    for r in all_runs:
        i = teq[r.name]
        det = None if i is None else np.broadcast_to(r.siou[:, i] >= DETECT_SIOU, wc.shape)
        b = stats_at(base, det, wc)
        fixed[r.name] = {k: _ci(v) for k, v in b.items()} | {"delta_DR_small": _ci(b["DR_small"] - b_base["DR_small"])}
    out["bootstrap"]["fixed"] = fixed

    # ---- bootstrap: t_eq re-chosen per replicate (sensitivity; needs per-frame baseline FPs at t*)
    if z1 is not None:
        fp_frame0 = z1.fp_sum[:, z1.t_star_index]
        if int(fp_frame0.sum()) != base.fp_sum0:
            raise AssertionError(f"z1 run: sum fp at t* = {int(fp_frame0.sum())} != baseline {base.fp_sum0}")
        cap = wf @ fp_frame0
        resel: dict[str, Any] = {}
        for r in all_runs:
            idx = t_eq_index_batch(wf @ r.fp_sum, r.grid_idx, cap)
            det = r.siou[:, np.where(idx >= 0, idx, 0)].T >= DETECT_SIOU          # [B, n_comp]
            b = stats_at(base, det, wc)
            infeasible = idx < 0
            b["R_rec"] = np.where(infeasible, 0.0, b["R_rec"])
            for k in ("L_lost", "DR_small"):
                b[k] = np.where(infeasible, np.nan, b[k])
            resel[r.name] = ({k: _ci(v) for k, v in b.items()}
                             | {"delta_DR_small": _ci(b["DR_small"] - b_base["DR_small"]),
                                "p_infeasible": float(infeasible.mean()),
                                "t_eq_quantiles": [float(np.quantile(np.asarray(r.thresholds)[idx[~infeasible]], q))
                                                   for q in (0.025, 0.5, 0.975)] if (~infeasible).any() else None})
        out["bootstrap"]["reselect"] = resel

    # ---- verdict (point estimates; CI of the selector's delta from the fixed bootstrap)
    p = out["runs"][primary]
    d: float | None = None
    lo: float | None = None
    d_rule: float | None = None
    if selector is not None:
        s_ = out["runs"][selector.name]
        if s_["feasible"]:
            d, lo = s_["delta_DR_small"], fixed[selector.name]["delta_DR_small"]["ci95"][0]
        d_rule = d if d is not None else -math.inf          # infeasible selector: delta condition fails
    out["verdict"] = {"primary_run": primary, "R_rec": p["R_rec"], "selector_run": None if selector is None
                      else selector.name, "selector_feasible": None if selector is None
                      else out["runs"][selector.name]["feasible"], "delta": d, "delta_ci95_low": lo,
                      "D1": verdict(p["R_rec"], d_rule, lo),
                      "rule": "R_rec<0.10 STOP; 0.10<=R_rec<0.25 SLAB; R_rec>=0.25 & delta>=0.08 & CI95_low>0 GO; "
                              "R_rec>=0.25 otherwise SLAB (A-lite); no selector: PENDING_SELECTOR"}
    return out


def d0_parity(records: Sequence[Mapping[str, Any]], t_star_index: int, d0: Mapping[str, Any]) -> dict[str, Any]:
    """z = 1 grid run at ``t*`` vs the D0 run: every component (area, sIoU) and per-frame fp_50 / tp_50 /
    n_pred_comp / n_gt_comp / ap_image / n_roi / n_pos must be identical (audit #10, observation 4)."""
    from roadobs.frame_records import component_rows_at, frames_at

    mine = sorted((c["image_id"], c["comp_idx"], c["area_px"], c["sIoU"]) for c in component_rows_at(records,
                                                                                                     t_star_index))
    ref = sorted((c["image_id"], c["comp_idx"], c["area_px"], c["sIoU"]) for c in d0["per_component"])
    d0_img = {r["image_id"]: r for r in d0["per_image"]}
    bad: list[str] = []
    for rc, f in zip(records, frames_at(records, t_star_index), strict=True):
        d = d0_img.get(rc["image_id"])
        if d is None:
            bad.append(f"{rc['image_id']}:missing_in_d0")
            continue
        m = {"fp_50": int(f.seg["fp_50"]), "tp_50": int(f.seg["tp_50"]), "n_pred_comp": len(f.seg.sIoU_pred),
             "n_gt_comp": len(f.seg.sIoU_gt), "ap_image": rc["ap_image"], "n_roi": rc["n_roi"], "n_pos": rc["n_pos"]}
        for k, v in m.items():
            dv = d[k]
            if not (v == dv or (isinstance(v, float) and isinstance(dv, float) and math.isnan(v) and math.isnan(dv))):
                bad.append(f"{rc['image_id']}:{k}")
    n_comp_bad = sum(a != b for a, b in zip(mine, ref, strict=False)) + abs(len(mine) - len(ref))
    return {"n_frames": len(records), "n_frames_d0": len(d0_img), "n_components": len(mine),
            "n_components_d0": len(ref), "n_component_mismatch": n_comp_bad, "n_per_image_mismatch": len(bad),
            "per_image_mismatch": bad[:20],
            "ok": n_comp_bad == 0 and not bad and len(records) == len(d0_img) and bool(mine)}


# --------------------------------------------------------------------------------------
# shard loading (production path; also exercised by self_test)
# --------------------------------------------------------------------------------------
def load_tag(out_dir: Any, tag: str, base: Baseline, manifest_sha256: str,
             grid: Sequence[float]) -> tuple[RunTable, list[dict[str, Any]], list[dict[str, Any]]]:
    """Read + merge every shard of ``<out_dir>/<tag>/`` (clean-tree shards only) into a ``RunTable``."""
    from pathlib import Path

    from roadobs.frame_records import merge_shards, read_shard

    paths = sorted((Path(out_dir) / tag).glob("shard-*of*.json.gz"))
    if not paths:
        raise FileNotFoundError(f"no shards in {Path(out_dir) / tag}")
    shards = [read_shard(p) for p in paths]
    if {s["manifest_sha256"] for s in shards} != {manifest_sha256}:
        raise AssertionError(f"{tag}: shards were produced on a different manifest")
    recs = merge_shards(shards, base.image_ids, require_clean=True)
    s0 = shards[0]
    if float(s0["t_star"]) != base.t_star:
        raise AssertionError(f"{tag}: shard t* {s0['t_star']} != baseline t* {base.t_star}")
    table = run_table(recs, s0["thresholds"], int(s0["t_star_index"]), base, name=tag, z=float(s0["z"]), grid=grid)
    return table, recs, shards


# --------------------------------------------------------------------------------------
# self-test (CPU, synthetic frames through the official evaluator)
# --------------------------------------------------------------------------------------
_BLOBS: Final[tuple[tuple[int, int], ...]] = ((82, 142), (100, 166), (84, 170))   # 10x10 road blobs, clear of rects
# llr of the 3 false-positive blobs per frame and run: the FP curve (hence t_eq) differs between runs:
# base / sel: 2 blobs above t* = -4.3, a 3rd at -4.8 -> t_eq = -4.5; zoom: 3rd at -5.2 -> t_eq = -5.0;
# bad: all 3 above the top of the grid (+2.0) -> infeasible, R_rec := 0.
_BLOB_LLR: Final[dict[str, tuple[float, float, float]]] = {
    "base": (-3.0, -3.0, -4.8), "zoom": (-3.5, -3.5, -5.2), "sel": (-3.0, -3.0, -4.8), "bad": (3.0, 3.0, 3.0)}


def _synthetic_maps(labels: Mapping[str, np.ndarray], seed: int) -> dict[str, dict[str, np.ndarray]]:
    """llr-like maps per frame: ``base`` (misses ~60 % of the small objects), ``zoom`` (recovers ~60 % of those
    misses, loses ~10 % of the hits), ``sel`` (recovers ~35 %), ``bad`` (zoom objects, FP blobs above the grid)."""
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, np.ndarray]] = {}
    for iid, lab in labels.items():
        cc, n = ndimage.label(lab == 1)
        base = rng.normal(-7.0, 0.5, lab.shape)
        zoom, sel = base.copy(), base.copy()
        for c in range(1, n + 1):
            m = cc == c
            area = int(m.sum())
            on = lambda: rng.normal(0.5, 0.3, area)          # noqa: E731
            off = lambda: rng.normal(-6.5, 0.3, area)        # noqa: E731
            if area >= 1024:
                v = rng.normal(1.0, 0.3, area)
                base[m], zoom[m], sel[m] = v, v, v
                continue
            hit = rng.random() < 0.4
            base[m] = on() if hit else off()
            zoom[m] = (off() if rng.random() < 0.1 else base[m]) if hit else (on() if rng.random() < 0.6 else base[m])
            sel[m] = base[m] if hit else (on() if rng.random() < 0.35 else base[m])
        bad = zoom.copy()
        maps = {"base": base, "zoom": zoom, "sel": sel, "bad": bad}
        for kind, mp in maps.items():
            for (r, c), v in zip(_BLOBS, _BLOB_LLR[kind], strict=True):
                mp[r:r + 10, c:c + 10] = rng.normal(v, 0.05, (10, 10))
        out[iid] = {k: v.astype(np.float32) for k, v in maps.items()}
    return out


def self_test(work_dir: Any, n_boot: int = 400) -> dict[str, Any]:
    """Raises AssertionError on the first failed check; returns the list of passed checks + the synthetic report."""
    import copy
    import types
    from pathlib import Path

    from roadobs.frame_records import make_record, threshold_grid, write_shard

    sw = _sw()
    checks: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            raise AssertionError(f"self-test: {msg}")
        checks.append(msg)

    # 1. threshold rule on hand-made curves
    gi = [0, 1, 2, 3, 4]
    check(t_eq_index(np.array([9, 5, 3, 2, 1]), gi, 3) == 2, "t_eq: monotone curve")
    check(t_eq_index(np.array([9, 2, 4, 2, 1]), gi, 3) == 3, "t_eq: dip below cap before a violation is ignored")
    check(t_eq_index(np.array([9, 5, 3, 2, 4]), gi, 3) is None, "t_eq: top of grid above cap -> infeasible")
    check(t_eq_index(np.array([1, 1, 1, 1, 1]), gi, 3) == 0, "t_eq: always feasible -> grid bottom")
    rng = np.random.default_rng(1)
    fp = rng.integers(0, 6, size=(500, 7))
    cap = rng.integers(0, 6, size=500).astype(float)
    perm = [3, 0, 6, 2, 5, 1, 4]                                              # grid order != storage order
    ref = np.array([-1 if (i := t_eq_index(fp[b], perm, cap[b])) is None else i for b in range(500)])
    check(bool(np.array_equal(t_eq_index_batch(fp, perm, cap), ref)), "t_eq_index_batch == t_eq_index (500 cases)")

    # 2. verdict boundaries (round-2 table + rule §7)
    check(verdict(0.0999, None, None) == "STOP" and verdict(0.10, None, None) == "SLAB", "verdict: STOP/SLAB edge")
    check(verdict(0.2499, 0.5, 0.4) == "SLAB" and verdict(0.25, None, None) == "PENDING_SELECTOR", "verdict: SLAB/GO edge")
    check(verdict(0.25, 0.08, 0.01) == "GO" and verdict(0.25, 0.0799, 0.01) == "SLAB", "verdict: delta >= +8 pp")
    check(verdict(0.30, 0.20, 0.0) == "SLAB" and verdict(0.30, 0.20, -0.01) == "SLAB", "verdict: CI95 low must be > 0")

    # 3. synthetic frames -> official evaluator + compact records
    manifest, labels = sw._synthetic(n_seq=8, per_seq=3)
    ids = [e.image_id for e in manifest]
    seqs = [e.seq_id for e in manifest]
    maps = _synthetic_maps(labels, seed=7)
    grid = threshold_grid(-8.0, 2.0, 0.5)
    t_star = -4.3                                                           # off-grid, like the real t*
    thresholds = [*grid, t_star]
    ti = len(grid)

    def evaluate(kind: str, t: float) -> Any:
        ev = sw.SMIYCEvaluator(manifest, sw.EvalConfig(track="obstacle", fixed_thresh_p=t, exact_pixel_metrics=False))
        for iid in ids:
            ev.add(iid, maps[iid][kind], labels[iid])
        return ev.finalize()

    r0 = evaluate("base", t_star)
    d0 = {"n_evaluated": r0.n_evaluated, "n_manifest": r0.n_manifest, "metrics": r0.metrics,
          "per_image": [dict(r, ap_image=math.nan) for r in r0.per_image], "per_component": r0.per_component}
    items = [{"image_id": i, "seq_id": s} for i, s in zip(ids, seqs, strict=True)]
    base = baseline_from_d0(d0, items)
    check(bool(base.small.sum() == 2 * len(ids)), "baseline: 2 small components per synthetic frame")
    check(0 < int(base.miss_small.sum()) < int(base.small.sum()), "baseline: has both misses and hits")

    work = Path(work_dir)
    msha = "synthetic-manifest"
    for kind, tag in (("base", "z1"), ("zoom", "z2"), ("sel", "sel"), ("bad", "bad")):
        recs = [make_record(maps[i][kind], labels[i], thresholds, image_id=i, seq_id=s, exact_ap=False)
                for i, s in zip(ids, seqs, strict=True)]
        halves = (ids[:12], ids[12:])                                    # 2 shards on whole sequences (3 frames each)
        for k, h in enumerate(halves):
            hdr = {"tag": tag, "z": {"z1": 1.0, "z2": 2.0, "sel": 2.0, "bad": 1.5}[tag], "mode": "synthetic",
                   "thresholds": thresholds, "t_star": t_star, "t_star_index": ti, "manifest_sha256": msha,
                   "plan_sha256": f"plan-{tag}", "num_shards": 2, "shard_index": k, "worker_git_sha": "x",
                   "worker_git_dirty": False}
            write_shard(work / tag / f"shard-{k:02d}of02.json.gz", hdr, [r for r in recs if r["image_id"] in h])
    z1, z1_recs, _ = load_tag(work, "z1", base, msha, grid)
    z2, z2_recs, _ = load_tag(work, "z2", base, msha, grid)
    sel, _, _ = load_tag(work, "sel", base, msha, grid)
    badr, _, _ = load_tag(work, "bad", base, msha, grid)

    # 4. merge guards
    hdr_dirty = {"tag": "dirty", "z": 1.0, "mode": "synthetic", "thresholds": thresholds, "t_star": t_star,
                 "t_star_index": ti, "manifest_sha256": msha, "plan_sha256": "p", "num_shards": 1, "shard_index": 0,
                 "worker_git_sha": "x", "worker_git_dirty": True}
    write_shard(work / "dirty" / "shard-00of01.json.gz", hdr_dirty, z1_recs)
    try:
        load_tag(work, "dirty", base, msha, grid)
        check(False, "merge: dirty shard rejected")
    except AssertionError as e:
        check("clean git tree" in str(e), "merge: dirty shard rejected")

    # 5. z = 1 grid run reproduces the baseline at t* (and a perturbed copy is caught)
    par = d0_parity(z1_recs, ti, d0)
    check(par["ok"] and par["n_components"] == len(base.comp_keys), "d0_parity: z1 records == evaluator at t*")
    bad = copy.deepcopy(z1_recs)
    bad[5]["seg"][ti]["sIoU_gt"][0] += 1e-12
    check(not d0_parity(bad, ti, d0)["ok"], "d0_parity: 1e-12 sIoU perturbation detected")
    check(int(z1.fp_sum[:, ti].sum()) == base.fp_sum0, "fp_sum at t* (records) == fp_mean * 11 (evaluator)")

    # 6. analysis vs brute force through the official evaluator
    res = analyze(base, [z2, z1, badr], primary="z2", selector=sel, z1=z1, n_boot=n_boot)
    t_eqs = {k: res["runs"][k]["t_eq"] for k in ("z2", "z1", "sel", "bad")}
    check(t_eqs == {"z2": -5.0, "z1": -4.5, "sel": -4.5, "bad": None}, f"t_eq differs between runs as designed {t_eqs}")
    rb_ = res["runs"]["bad"]
    check(not rb_["feasible"] and rb_["R_rec"] == 0.0 and math.isnan(rb_["DR_small"])
          and res["bootstrap"]["fixed"]["bad"]["R_rec"]["ci95"] == [0.0, 0.0]
          and res["bootstrap"]["reselect"]["bad"]["p_infeasible"] == 1.0, "infeasible run: R_rec := 0, DR undefined")
    only = analyze(base, [z2], primary="z2", n_boot=50)
    check(only["verdict"]["D1"] == ("PENDING_SELECTOR" if only["runs"]["z2"]["R_rec"] >= R_REC_GO else
                                    verdict(only["runs"]["z2"]["R_rec"], None, None)), "verdict without selector")
    inf_sel = analyze(base, [z2], primary="z2", selector=badr, n_boot=50)["verdict"]
    check(inf_sel["delta"] is None and inf_sel["D1"] == verdict(inf_sel["R_rec"], -math.inf, None) != "PENDING_SELECTOR",
          "infeasible selector -> delta condition fails (never PENDING_SELECTOR)")
    fp0 = float(r0.metrics["fp_per_frame"])
    check(abs(base.fp0 - fp0) < 1e-12, "fp0 from integer sums == evaluator fp_per_frame")
    from roadobs.frame_records import segment_metrics_at

    for name, recs_, tab in (("z2", z2_recs, z2), ("z1", z1_recs, z1)):
        fpc = [segment_metrics_at(recs_, i)["fp_per_frame"] for i in range(len(thresholds))]
        brute = None
        for j in range(len(tab.grid_idx)):
            if all(fpc[i] <= fp0 + 1e-12 for i in tab.grid_idx[j:]):
                brute = tab.grid_idx[j]
                break
        check(res["runs"][name]["t_eq_index"] == brute, f"{name}: t_eq == brute force on evaluator fp_per_frame")
        if brute is None:
            continue
        rz = evaluate({"z2": "zoom", "z1": "base"}[name], thresholds[brute])
        rows = {(c["image_id"], c["comp_idx"]): c for c in rz.per_component}
        hit = np.asarray([rows[k]["sIoU"] >= 0.5 for k in base.comp_keys])
        m, h, s = base.miss_small, base.hit_small, base.small
        exp = {"R_rec": (hit & m).sum() / m.sum(), "L_lost": (~hit & h).sum() / h.sum(), "DR_small": (hit & s).sum() / s.sum()}
        check(all(abs(res["runs"][name][k] - v) < 1e-12 for k, v in exp.items()),
              f"{name}: R_rec / L_lost / DR_small == evaluator per_component at t_eq")
        check(abs(rz.metrics["fp_per_frame"] - res["runs"][name]["fp_per_frame_at_t_eq"]) < 1e-12
              and rz.metrics["fp_per_frame"] <= fp0 + 1e-12, f"{name}: evaluator fp_per_frame at t_eq <= fp0")
        if name == "z2":
            # bootstrap draws identical to eval/smiyc_wrapper.paired_block_bootstrap (fp_per_frame delta, fixed thr)
            bs = sw.paired_block_bootstrap(types.SimpleNamespace(frames=r0.frames), types.SimpleNamespace(frames=rz.frames),
                                           "fp_per_frame", n_boot=n_boot, seed=SEED)
            wf = block_weights(seqs, n_boot, SEED)
            fz, fb = z2.fp_sum[:, brute], z1.fp_sum[:, ti]
            dl = (wf @ fz) / N_SIOU / wf.sum(axis=1) - (wf @ fb) / N_SIOU / wf.sum(axis=1)
            lo, hi = np.quantile(dl, [0.025, 0.975])
            check(float(lo) == bs.ci_low and float(hi) == bs.ci_high and float(np.mean(dl <= 0)) == bs.p_delta_le_0,
                  "block_weights reproduce paired_block_bootstrap exactly (fp_per_frame CI and p)")
            # DR_small delta via the evaluator's per-component rows on the same draws
            blocks: dict[str, list[int]] = {}
            for i, s_ in enumerate(seqs):
                blocks.setdefault(s_, []).append(i)
            bl = list(blocks.values())
            rng_ = np.random.default_rng(SEED)
            rb = {(c["image_id"], c["comp_idx"]): c["sIoU"] >= 0.5 for c in r0.per_component}
            small_of: dict[str, list[tuple[str, int]]] = {i: [] for i in ids}
            for c in r0.per_component:
                if c["area_bin"] in SMALL_BINS:
                    small_of[c["image_id"]].append((c["image_id"], c["comp_idx"]))
            d_ref = []
            for _ in range(n_boot):
                ks = [k for b in rng_.integers(0, len(bl), size=len(bl)) for i in bl[b] for k in small_of[ids[i]]]
                d_ref.append(np.mean([rows[k]["sIoU"] >= 0.5 for k in ks]) - np.mean([rb[k] for k in ks]))
            lo2, hi2 = np.quantile(np.asarray(d_ref), [0.025, 0.975])
            ci = res["bootstrap"]["fixed"]["z2"]["delta_DR_small"]["ci95"]
            check(abs(ci[0] - lo2) < 1e-12 and abs(ci[1] - hi2) < 1e-12,
                  "fixed bootstrap delta_DR_small CI == brute-force resampling of evaluator rows")
    check(res["verdict"]["D1"] in ("GO", "SLAB", "STOP"), f"verdict computed with selector: {res['verdict']['D1']}")
    check("reselect" in res["bootstrap"] and all(math.isfinite(res["bootstrap"]["reselect"][n]["R_rec"]["ci95"][0])
                                                 for n in ("z2", "z1", "sel")), "reselect bootstrap finite")
    z1r = res["bootstrap"]["reselect"]["z1"]
    check(z1r["p_infeasible"] == 0.0 and z1r["t_eq_quantiles"] == [-4.5, -4.5, -4.5],
          "reselect: z1 t_eq stable across replicates on per-frame-identical FP blobs")
    return {"n_checks": len(checks), "checks": checks, "synthetic_report": res}
