"""METHOD VoI / step 0: the window-selection space at equal cost ``B = N_DD`` (no data, no model).

Everything a resolution selector may choose, and what it costs, fixed **before** any selector value map or GPU job
(``coord/DECISIONS.md`` AMD-METHOD-V-00). Value maps (fixed band, top-K uncertainty, analytic VoI, learned marginal
utility, GT oracle), the fusion calibration at ``z = 2`` and the decision rule H-v1 come in later commits and only
plug a non-negative native value map into ``greedy_cover``.

Cost model
----------
* **Unit** = one forward of the frozen UEM D-D on one ``518 x 1036`` window (``SOLVER.EVAL_WINDOW_SIZE`` of the
  checkpoint; never changed). Window count, not pixels, is what the latency protocol (ABAB) measures per frame.
* **Baseline** = UEM D-D official at ``z = 1`` on a ``1024 x 2048`` frame: upstream sliding window, stride 140,
  ``5 x 9 = 45`` windows = ``N_DD`` = ``B``.
* **Every arm** = coarse pass at ``z_low = 519/1024`` (upstream loop, 4 windows; the smallest zoom >= 0.5 the
  frozen loop runs unchanged, AMD-PREREG-D2-01) + ``K`` fine windows at ``z_fine``, with ``N_COARSE + K <= B``,
  i.e. ``K <= 41``. Spending less than ``B`` is allowed and is reported as a latency saving.

Fine windows at ``z_fine = 2`` (the D1 oracle scale) on the ``2048 x 4096`` zoomed frame
------------------------------------------------------------------------------------------
* ``candidate_windows(z)``: the upstream sliding-window list at the zoomed size (stride 140): ``12 x 23 = 276``
  windows at ``z = 2`` (``45`` at ``z = 1``). All starts are even, so each covers an integral native rectangle
  ``[i/2, i/2 + 259) x [j/2, j/2 + 518)``. Data-dependent selectors choose from this list only.
* ``sahi_windows``: SAHI ``get_slice_bboxes`` (sahi 0.11, ``slicing.py``; transcribed, not imported) with its
  default ``overlap_ratio = 0.2`` and slice = model window on the zoomed frame: ``5 x 5 = 25`` (cost 29). SAHI's
  ``perform_standard_pred`` full-image pass is the coarse ``z_low`` pass. Canonical setting, under budget.
* ``uniform_windows``: the densest ``r x c`` tiling with ``r * c <= K_MAX`` that covers the zoomed frame, starts
  ``round(k * (L - l) / (n - 1))``; ties -> smaller ``|r - c|``, then more columns: ``5 x 8 = 40`` (cost 44), the
  upstream 5-row layout replayed at ``z = 2``. This is SAHI at equal budget.

Native coverage at ``z = 2``: the read-back is ``F.interpolate(bilinear, align_corners=False, antialias=False)`` to
the native size, which at exactly ``z = 2`` is the mean of the 2 x 2 children ``{2y, 2y+1} x {2x, 2x+1}``
(``zoom_oracle``). A native pixel is **fine-covered** iff all four children lie in the union of the selected fine
windows; every other native pixel keeps the coarse score (fusion rule fixed in V-01). At ``z = 1`` the read-back is
the identity.

Selection engine
----------------
``greedy_cover(value, rects, k_max, gamma)``: weighted maximum coverage with diminishing multiplicity. Picking a
window covering native pixel ``p`` for the ``(m + 1)``-th time adds ``value[p] * gamma**m``; ``gamma = 0`` counts
first coverage only (then the greedy stops as soon as no positive value is left, spending fewer than ``k_max``
windows), ``0 < gamma < 1`` spends the rest on overlap (ensembling). The objective is monotone submodular for
``gamma in [0, 1]``, so the plain greedy is within ``1 - 1/e`` of the optimum. Gains are exact sums from a 2-D
prefix table (float64); ties -> lowest candidate index (upstream order), so the selection is deterministic.

Pure numpy, CPU only. ``self_test()``: candidate list == ``uem_dd.upstream_windows`` (276 / 45 / 4), SAHI vs an
independent transcription and hand counts, uniform tiling rule and full coverage, native coverage vs the real
bilinear read-back (torch CPU), prefix gains vs brute force, greedy vs exhaustive search on small instances
(``>= 1 - 1/e``, exact on disjoint candidates), budget / stop / tie / validation behaviour.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any, Final

import numpy as np

from roadobs.inference.uem_dd import upstream_windows

H_IMG: Final[int] = 1024
W_IMG: Final[int] = 2048
WINDOW: Final[tuple[int, int]] = (518, 1036)        # UEM D-D SOLVER.EVAL_WINDOW_SIZE (checkpoint hparams)
STRIDE: Final[tuple[int, int]] = (140, 140)         # UEM D-D SOLVER.EVAL_STRIDE
Z_LOW: Final[float] = 519 / 1024
Z_FINE: Final[float] = 2.0
N_DD: Final[int] = 45                               # baseline windows at z = 1 on 1024 x 2048
B_BUDGET: Final[int] = N_DD
N_COARSE: Final[int] = 4                            # upstream windows at z_low (519 x 1038)
K_MAX: Final[int] = B_BUDGET - N_COARSE             # 41
SAHI_OVERLAP: Final[float] = 0.2                    # sahi default overlap_height_ratio / overlap_width_ratio

Rect = tuple[int, int, int, int]                    # half-open (y0, y1, x0, x1)


# --------------------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------------------
def zoomed_hw(z: float, h: int = H_IMG, w: int = W_IMG) -> tuple[int, int]:
    if not (z > 0 and math.isfinite(z)):
        raise ValueError(f"zoom must be positive and finite, got {z}")
    return int(round(z * h)), int(round(z * w))


def candidate_windows(z: float, h: int = H_IMG, w: int = W_IMG) -> list[Rect]:
    """Upstream sliding-window list ``(i, i_end, j, j_end)`` at the zoomed size (zoomed coordinates, upstream order)."""
    hz, wz = zoomed_hw(z, h, w)
    return upstream_windows(hz, wz, WINDOW, STRIDE)


def sahi_slices(image_h: int, image_w: int, slice_h: int, slice_w: int, overlap_h: float, overlap_w: float
                ) -> list[Rect]:
    """SAHI ``get_slice_bboxes`` loop (sahi 0.11 ``slicing.py``), returned as ``(y0, y1, x0, x1)`` in SAHI order."""
    if slice_h > image_h or slice_w > image_w:
        raise ValueError("slice larger than the image")
    out: list[Rect] = []
    y_overlap, x_overlap = int(overlap_h * slice_h), int(overlap_w * slice_w)
    y_min = y_max = 0
    while y_max < image_h:
        x_min = x_max = 0
        y_max = y_min + slice_h
        while x_max < image_w:
            x_max = x_min + slice_w
            if y_max > image_h or x_max > image_w:
                xmax, ymax = min(image_w, x_max), min(image_h, y_max)
                out.append((max(0, ymax - slice_h), ymax, max(0, xmax - slice_w), xmax))
            else:
                out.append((y_min, y_max, x_min, x_max))
            x_min = x_max - x_overlap
        y_min = y_max - y_overlap
    return out


def sahi_windows(z: float = Z_FINE, overlap: float = SAHI_OVERLAP, h: int = H_IMG, w: int = W_IMG) -> list[Rect]:
    hz, wz = zoomed_hw(z, h, w)
    return sahi_slices(hz, wz, WINDOW[0], WINDOW[1], overlap, overlap)


def _even_starts(length: int, win: int, n: int) -> list[int]:
    if n == 1:
        if length != win:
            raise ValueError("one window cannot cover a longer axis")
        return [0]
    return [int(round(k * (length - win) / (n - 1))) for k in range(n)]


def uniform_layout(k_max: int = K_MAX, z: float = Z_FINE, h: int = H_IMG, w: int = W_IMG) -> tuple[int, int]:
    """``(rows, cols)`` of the densest full-coverage tiling with ``rows * cols <= k_max`` (ties: min |r - c|, more cols)."""
    hz, wz = zoomed_hw(z, h, w)
    r_min, c_min = math.ceil(hz / WINDOW[0]), math.ceil(wz / WINDOW[1])
    best: tuple[int, int, int] | None = None
    for r in range(r_min, k_max + 1):
        for c in range(c_min, k_max // r + 1):
            key = (r * c, -abs(r - c), c)
            if best is None or key > best:
                best = key
    if best is None:
        raise ValueError(f"no full-coverage tiling fits in {k_max} windows at z = {z}")
    n, _, c = best
    return n // c, c


def uniform_windows(k_max: int = K_MAX, z: float = Z_FINE, h: int = H_IMG, w: int = W_IMG) -> list[Rect]:
    hz, wz = zoomed_hw(z, h, w)
    r, c = uniform_layout(k_max, z, h, w)
    ys, xs = _even_starts(hz, WINDOW[0], r), _even_starts(wz, WINDOW[1], c)
    return [(y, y + WINDOW[0], x, x + WINDOW[1]) for y in ys for x in xs]


def zoomed_coverage(rects: Sequence[Rect], z: float = Z_FINE, h: int = H_IMG, w: int = W_IMG) -> np.ndarray:
    """``(Hz, Wz)`` int32 multiplicity of the selected windows on the zoomed frame."""
    hz, wz = zoomed_hw(z, h, w)
    cov = np.zeros((hz, wz), dtype=np.int32)
    for y0, y1, x0, x1 in rects:
        if not (0 <= y0 < y1 <= hz and 0 <= x0 < x1 <= wz):
            raise ValueError(f"window {(y0, y1, x0, x1)} outside the {hz}x{wz} zoomed frame")
        cov[y0:y1, x0:x1] += 1
    return cov


def native_fine_mask(rects: Sequence[Rect], z: float = Z_FINE, h: int = H_IMG, w: int = W_IMG) -> np.ndarray:
    """``(H, W)`` bool: native pixels whose whole read-back footprint lies in the union of ``rects`` (z in {1, 2})."""
    if z not in (1.0, 2.0):
        raise ValueError("native read-back footprint is implemented for z in {1, 2} only")
    cov = zoomed_coverage(rects, z, h, w) > 0
    if z == 1.0:
        return cov
    return cov.reshape(h, 2, w, 2).all(axis=(1, 3))


def native_rect(rect: Rect, z: float = Z_FINE) -> Rect:
    """Native rectangle fine-covered by one window alone (exact for even starts/ends at z = 2, identity at z = 1)."""
    y0, y1, x0, x1 = rect
    if z == 1.0:
        return rect
    if z != 2.0:
        raise ValueError("native_rect is implemented for z in {1, 2} only")
    return (-(-y0 // 2), y1 // 2, -(-x0 // 2), x1 // 2)


def arm_cost(n_fine: int, n_coarse: int = N_COARSE, budget: int = B_BUDGET) -> int:
    """Forward calls per frame of an arm; raises if it exceeds ``B = N_DD``."""
    if n_fine < 0 or n_coarse < 0:
        raise ValueError("window counts must be non-negative")
    cost = n_coarse + n_fine
    if cost > budget:
        raise ValueError(f"cost {cost} = {n_coarse} coarse + {n_fine} fine exceeds B = {budget}")
    return cost


# --------------------------------------------------------------------------------------
# selection engine
# --------------------------------------------------------------------------------------
def _prefix(a: np.ndarray) -> np.ndarray:
    p = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.float64)
    np.cumsum(np.cumsum(a, axis=0, dtype=np.float64), axis=1, out=p[1:, 1:])
    return p


def rect_sums(a: np.ndarray, rects: Sequence[Rect]) -> np.ndarray:
    """Exact float64 sum of ``a`` over each half-open native rectangle (2-D prefix table)."""
    p = _prefix(a)
    r = np.asarray(rects, dtype=np.int64).reshape(-1, 4)
    return p[r[:, 1], r[:, 3]] - p[r[:, 0], r[:, 3]] - p[r[:, 1], r[:, 2]] + p[r[:, 0], r[:, 2]]


def greedy_cover(value: np.ndarray, rects: Sequence[Rect], k_max: int, gamma: float = 0.0
                 ) -> dict[str, Any]:
    """Greedy weighted max-coverage of ``value`` (native, >= 0, finite) by at most ``k_max`` native rectangles.

    Returns ``{"selected": [indices in pick order], "gains": [...], "objective": float, "multiplicity": (H, W) int32}``.
    Stops early when the best marginal gain is <= 0.
    """
    v = np.asarray(value, dtype=np.float64)
    if v.ndim != 2 or not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("value map must be a finite, non-negative 2-D array")
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must lie in [0, 1], got {gamma}")
    if k_max < 0:
        raise ValueError("k_max must be >= 0")
    h, w = v.shape
    rr = [tuple(int(t) for t in r) for r in rects]
    for y0, y1, x0, x1 in rr:
        if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
            raise ValueError(f"rectangle {(y0, y1, x0, x1)} outside the {h}x{w} value map")
    mult = np.zeros((h, w), dtype=np.int32)
    weight = v.copy()                       # value[p] * gamma**mult[p]
    taken = np.zeros(len(rr), dtype=bool)
    selected: list[int] = []
    gains: list[float] = []
    for _ in range(min(k_max, len(rr))):
        g = rect_sums(weight, rr)
        g[taken] = -np.inf
        k = int(np.argmax(g))               # first maximum = lowest index on ties
        if not g[k] > 0.0:
            break
        y0, y1, x0, x1 = rr[k]
        taken[k] = True
        selected.append(k)
        gains.append(float(g[k]))
        mult[y0:y1, x0:x1] += 1
        weight[y0:y1, x0:x1] *= gamma
    return {"selected": selected, "gains": gains, "objective": float(sum(gains)), "multiplicity": mult}


def cover_objective(value: np.ndarray, rects: Sequence[Rect], chosen: Sequence[int], gamma: float = 0.0) -> float:
    """Brute-force objective ``sum_p value[p] * sum_{m < mult(p)} gamma**m`` of a chosen set (reference)."""
    v = np.asarray(value, dtype=np.float64)
    mult = np.zeros(v.shape, dtype=np.int64)
    for k in chosen:
        y0, y1, x0, x1 = rects[k]
        mult[y0:y1, x0:x1] += 1
    if gamma == 1.0:
        geo = mult.astype(np.float64)
    elif gamma == 0.0:
        geo = (mult > 0).astype(np.float64)
    else:
        geo = (1.0 - gamma ** mult) / (1.0 - gamma)
    return float((v * geo).sum())


# --------------------------------------------------------------------------------------
# self-test (synthetic; no data, no model)
# --------------------------------------------------------------------------------------
def _sahi_reference(image_h: int, image_w: int, sh: int, sw: int, oh: float, ow: float) -> list[list[int]]:
    """Independent transcription of sahi.slicing.get_slice_bboxes (returns [xmin, ymin, xmax, ymax] like SAHI)."""
    slice_bboxes = []
    y_max = y_min = 0
    y_overlap = int(oh * sh)
    x_overlap = int(ow * sw)
    while y_max < image_h:
        x_min = x_max = 0
        y_max = y_min + sh
        while x_max < image_w:
            x_max = x_min + sw
            if y_max > image_h or x_max > image_w:
                xmax = min(image_w, x_max)
                ymax = min(image_h, y_max)
                xmin = max(0, xmax - sw)
                ymin = max(0, ymax - sh)
                slice_bboxes.append([xmin, ymin, xmax, ymax])
            else:
                slice_bboxes.append([x_min, y_min, x_max, y_max])
            x_min = x_max - x_overlap
        y_min = y_max - y_overlap
    return slice_bboxes


def self_test() -> dict[str, Any]:
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    rng = np.random.default_rng(0)

    # ---- candidate lists == upstream loop; budget constants
    c2, c1, cl = candidate_windows(2.0), candidate_windows(1.0), candidate_windows(Z_LOW)
    info["n_candidates"] = {"z2": len(c2), "z1": len(c1), "z_low": len(cl)}
    checks["candidates_z2_276"] = len(c2) == 276 and c2 == upstream_windows(2048, 4096, WINDOW, STRIDE)
    checks["baseline_z1_is_N_DD"] = len(c1) == N_DD == 45
    checks["coarse_z_low_is_4"] = len(cl) == N_COARSE == 4 and zoomed_hw(Z_LOW) == (519, 1038)
    checks["k_max_41"] = K_MAX == 41
    checks["candidates_z2_even_starts"] = all(v % 2 == 0 for r in c2 for v in r)
    checks["candidates_z2_full_coverage"] = bool(native_fine_mask(c2).all())

    # ---- SAHI: transcription equality, hand counts, coverage
    s = sahi_windows()
    ref = _sahi_reference(2048, 4096, 518, 1036, 0.2, 0.2)
    checks["sahi_eq_reference"] = s == [(b[1], b[3], b[0], b[2]) for b in ref]
    ys, xs = sorted({r[0] for r in s}), sorted({r[2] for r in s})
    info["sahi"] = {"n": len(s), "row_starts": ys, "col_starts": xs, "cost": arm_cost(len(s))}
    checks["sahi_hand_counts"] = (len(s) == 25 and ys == [0, 415, 830, 1245, 1530]
                                  and xs == [0, 829, 1658, 2487, 3060])
    checks["sahi_full_native_coverage"] = bool(native_fine_mask(s).all())
    for args in ((100, 300, 40, 70, 0.2, 0.2), (97, 211, 33, 50, 0.35, 0.1), (64, 64, 64, 64, 0.2, 0.2)):
        a, b = sahi_slices(*args), _sahi_reference(*args)
        checks.setdefault("sahi_eq_reference_random", True)
        checks["sahi_eq_reference_random"] &= a == [(t[1], t[3], t[0], t[2]) for t in b]

    # ---- uniform tiling at budget
    u = uniform_windows()
    lay = uniform_layout()
    info["uniform"] = {"layout": lay, "n": len(u), "row_starts": sorted({r[0] for r in u}),
                       "col_starts": sorted({r[2] for r in u}), "cost": arm_cost(len(u))}
    checks["uniform_5x8"] = lay == (5, 8) and len(u) == 40 and arm_cost(len(u)) == 44
    checks["uniform_full_native_coverage"] = bool(native_fine_mask(u).all())
    checks["uniform_bounds"] = all(0 <= y0 and y1 <= 2048 and 0 <= x0 and x1 <= 4096 for y0, y1, x0, x1 in u)
    brute = max(((r * c, -abs(r - c), c), (r, c)) for r in range(4, 42) for c in range(4, 42) if r * c <= 41)[1]
    checks["uniform_rule_vs_brute"] = brute == lay
    checks["uniform_small_budgets"] = uniform_layout(16) == (4, 4) and uniform_layout(20) == (4, 5)
    try:
        uniform_layout(15)
        checks["uniform_infeasible_raises"] = False
    except ValueError:
        checks["uniform_infeasible_raises"] = True

    # ---- native coverage == real bilinear read-back (torch CPU), incl. odd starts / partial footprints
    try:
        import torch
        import torch.nn.functional as F

        hs, ws = 24, 40
        rects_odd = [(3, 20, 5, 31), (21, 48, 0, 17), (0, 7, 50, 80)]       # zoomed 48 x 80, odd edges
        cov = zoomed_coverage(rects_odd, 2.0, hs, ws)
        up = F.interpolate(torch.from_numpy((cov > 0).astype(np.float32))[None, None], size=(hs, ws),
                           mode="bilinear", align_corners=False, antialias=False)[0, 0].numpy()
        checks["native_mask_eq_bilinear_readback"] = bool(np.array_equal(native_fine_mask(rects_odd, 2.0, hs, ws),
                                                                         up == 1.0))
        z = rng.normal(size=(48, 80)).astype(np.float32)
        rb = F.interpolate(torch.from_numpy(z)[None, None], size=(hs, ws), mode="bilinear", align_corners=False,
                           antialias=False)[0, 0].numpy()
        checks["readback_z2_is_2x2_mean"] = bool(np.allclose(rb, z.reshape(hs, 2, ws, 2).mean(axis=(1, 3)),
                                                             atol=1e-6))
        info["torch_readback_check"] = True
    except ImportError:                                                     # pragma: no cover
        info["torch_readback_check"] = False
        checks["native_mask_eq_bilinear_readback"] = False
    # union matters: two odd-edged windows jointly cover a native pixel neither covers alone
    a_only = native_fine_mask([(0, 5, 0, 8)], 2.0, 4, 4)
    b_only = native_fine_mask([(5, 8, 0, 8)], 2.0, 4, 4)
    both = native_fine_mask([(0, 5, 0, 8), (5, 8, 0, 8)], 2.0, 4, 4)
    checks["native_mask_union"] = bool(not a_only[2].any() and not b_only[2].any() and both.all())
    checks["native_rect_even_exact"] = all(
        np.array_equal(native_fine_mask([r]), _rect_mask(native_rect(r), H_IMG, W_IMG)) for r in c2[::37])
    checks["native_rect_z2_size"] = all(native_rect(r)[1] - native_rect(r)[0] == 259 and
                                        native_rect(r)[3] - native_rect(r)[2] == 518 for r in c2)

    # ---- cost model
    try:
        arm_cost(42)
        checks["cost_over_budget_raises"] = False
    except ValueError:
        checks["cost_over_budget_raises"] = arm_cost(41) == 45 and arm_cost(0) == 4

    # ---- prefix-table gains == brute force
    val = rng.gamma(0.5, 1.0, (31, 47))
    rr = [(int(a), int(a) + int(b), int(c), int(c) + int(d)) for a, b, c, d in
          zip(rng.integers(0, 20, 60), rng.integers(1, 11, 60), rng.integers(0, 30, 60), rng.integers(1, 17, 60))]
    bf = np.array([val[y0:y1, x0:x1].sum() for y0, y1, x0, x1 in rr])
    checks["rect_sums_eq_brute"] = bool(np.allclose(rect_sums(val, rr), bf, rtol=1e-12, atol=1e-12))

    # ---- greedy vs exhaustive search (small instances), all gamma regimes
    worst = 1.0
    n_inst = 0
    exact_hits = 0
    rand_below = 0                          # negative control: a random k-subset must fall short of the optimum
    for t in range(40):
        hh, ww = 10, 14
        vv = rng.gamma(0.6, 1.0, (hh, ww)) * (rng.random((hh, ww)) < 0.6)
        cand = [(int(a), int(a) + int(b), int(c), int(c) + int(d)) for a, b, c, d in
                zip(rng.integers(0, 7, 9), rng.integers(2, 4, 9), rng.integers(0, 10, 9), rng.integers(2, 5, 9))]
        gam = (0.0, 0.5, 1.0)[t % 3]
        k = 3
        res = greedy_cover(vv, cand, k, gam)
        opt = max(cover_objective(vv, cand, ch, gam) for ch in itertools.combinations(range(len(cand)), k))
        obj_bf = cover_objective(vv, cand, res["selected"], gam)
        checks.setdefault("greedy_objective_eq_brute", True)
        checks["greedy_objective_eq_brute"] &= bool(math.isclose(res["objective"], obj_bf, rel_tol=1e-12,
                                                                 abs_tol=1e-12))
        if opt > 0:
            worst = min(worst, obj_bf / opt)
            exact_hits += int(math.isclose(obj_bf, opt, rel_tol=1e-12))
            rnd = [int(i) for i in rng.choice(len(cand), size=k, replace=False)]
            rand_below += int(cover_objective(vv, cand, rnd, gam) < opt * (1 - 1e-9))
        n_inst += 1
        checks.setdefault("greedy_gains_nonincreasing", True)
        checks["greedy_gains_nonincreasing"] &= all(a >= b - 1e-12 for a, b in zip(res["gains"], res["gains"][1:]))
    info["greedy_vs_opt"] = {"instances": n_inst, "worst_ratio": worst, "exact": exact_hits,
                             "random_subset_below_opt": rand_below}
    checks["greedy_ge_1_minus_1_over_e"] = worst >= 1.0 - 1.0 / math.e
    checks["brute_force_discriminates_random"] = rand_below >= n_inst // 2
    # disjoint candidates: greedy is exactly optimal (top-k by mass)
    vd = rng.gamma(1.0, 1.0, (8, 40))
    disj = [(0, 8, 5 * i, 5 * i + 5) for i in range(8)]
    rd = greedy_cover(vd, disj, 3, 0.0)
    top = list(np.argsort(-rect_sums(vd, disj), kind="stable")[:3])
    checks["greedy_disjoint_exact"] = rd["selected"] == [int(i) for i in top]

    # ---- stop / budget / ties / determinism / validation
    vz = np.zeros((20, 30))
    vz[2:4, 2:4] = 1.0
    rs = greedy_cover(vz, [(0, 10, 0, 10), (0, 10, 0, 10), (10, 20, 0, 10), (0, 5, 0, 5)], 4, 0.0)
    checks["greedy_gamma0_stops_when_exhausted"] = rs["selected"] == [0] and rs["objective"] == 4.0
    checks["greedy_ties_lowest_index"] = greedy_cover(np.ones((4, 4)), [(0, 2, 0, 4), (2, 4, 0, 4)], 1)["selected"] \
        == [0]
    checks["greedy_zero_value_selects_nothing"] = greedy_cover(np.zeros((5, 5)), [(0, 5, 0, 5)], 3)["selected"] == []
    rg = greedy_cover(np.ones((259 * 2, 518 * 2)), [(0, 259, 0, 518)] * 3, 3, 0.5)
    checks["greedy_gamma_overlap"] = rg["selected"] == [0, 1, 2] and math.isclose(
        rg["objective"], 259 * 518 * (1 + 0.5 + 0.25))
    big = rng.gamma(0.5, 1.0, (H_IMG, W_IMG))
    nr = [native_rect(r) for r in c2]
    r1, r2 = greedy_cover(big, nr, K_MAX, 0.0), greedy_cover(big.copy(), list(nr), K_MAX, 0.0)
    checks["greedy_deterministic_full_size"] = r1["selected"] == r2["selected"] and len(r1["selected"]) <= K_MAX
    checks["greedy_budget_respected"] = len(greedy_cover(big, nr, K_MAX, 0.5)["selected"]) == K_MAX
    info["full_size_gamma0_n_selected"] = len(r1["selected"])
    for bad_v, bad_g in ((np.full((4, 4), -1.0), 0.0), (np.full((4, 4), np.nan), 0.0), (np.ones((4, 4)), 1.5)):
        try:
            greedy_cover(bad_v, [(0, 2, 0, 2)], 1, bad_g)
            checks["greedy_validation"] = False
        except ValueError:
            checks.setdefault("greedy_validation", True)
    try:
        greedy_cover(np.ones((4, 4)), [(0, 5, 0, 2)], 1)
        checks["greedy_rect_bounds_checked"] = False
    except ValueError:
        checks["greedy_rect_bounds_checked"] = True

    checks = {k: bool(v) for k, v in checks.items()}
    return {"ok": all(checks.values()), "n_checks": len(checks), "n_pass": int(sum(checks.values())),
            "checks": checks, "info": info}


def _rect_mask(r: Rect, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[r[0]:r[1], r[2]:r[3]] = True
    return m


if __name__ == "__main__":  # pragma: no cover
    import json

    res = self_test()
    print(json.dumps(res, indent=1, default=float))
    raise SystemExit(0 if res["ok"] else 1)
