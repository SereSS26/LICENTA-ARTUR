"""Threshold grid of the V-01c arm records, widened upward (AMD-METHOD-V-01c-3a, ``coord/DECISIONS.md``).

``arm_grid()`` = ``g_maps.cal_grid()`` (49 points, step 1/8 on [-2, 4], untouched so the H-g2 / D1 pins stay valid)
followed by step 1/2 on (4, 24] (40 points) and step 2 on (24, 48] (12 points): 101 thresholds, all exact binary
fractions. Used only by the V-01c arm records of the decisive DEV-real run; the pinned DEV-synth shards keep the
49-point grid. The baseline ``t*`` / ``cap`` come from the baseline records and do not depend on this grid.

Because the first 49 points are ``cal_grid()`` itself, the first 49 per-threshold entries of a record are bit-identical
to a ``cal_grid()`` record of the same map (``make_record`` is per-threshold), and an arm feasible on ``cal_grid()``
keeps its ``t_eq`` unless its FP count exceeds ``cap`` again above 4 (component splitting); then ``t_eq`` moves up,
which can only lower its F1 / recall (conservative).
"""

from __future__ import annotations

import sys
from typing import Final

from roadobs.method import g_maps as GM

EXT_SEGMENTS: Final[tuple[tuple[float, float, float], ...]] = ((4.0, 24.0, 0.5), (24.0, 48.0, 2.0))  # (lo, hi], step
N_THRESHOLDS: Final[int] = 101


def arm_grid() -> list[float]:
    grid = list(GM.cal_grid())
    for lo, hi, step in EXT_SEGMENTS:
        if grid[-1] != lo:
            raise AssertionError("extension segments must be contiguous with the grid")
        n = int(round((hi - lo) / step))
        grid += [lo + step * k for k in range(1, n + 1)]
        if grid[-1] != hi:
            raise AssertionError("extension segment does not end on its upper edge")
    if len(grid) != N_THRESHOLDS or any(b <= a for a, b in zip(grid, grid[1:])):
        raise AssertionError("arm grid must have 101 strictly increasing points")
    if any(g * 8 != round(g * 8) for g in grid):
        raise AssertionError("arm grid must be exact multiples of 1/8")
    return grid


def self_test() -> int:
    import numpy as np

    g, c = arm_grid(), GM.cal_grid()
    checks = {
        "len_101": len(g) == 101,
        "prefix_is_cal_grid": g[:len(c)] == c and len(c) == 49,
        "edges": (g[0], g[48], g[49], g[88], g[89], g[-1]) == (-2.0, 4.0, 4.5, 24.0, 26.0, 48.0),
        "steps": (set(np.diff(g[:49])) == {0.125} and set(np.diff(g[48:89])) == {0.5}
                  and set(np.diff(g[88:])) == {2.0}),
        "t_common_kept": 0.875 in g and g.index(0.875) == c.index(0.875),
        "covers_devsynth_max_neg": g[-1] >= 23.0,          # max negative score of any K41 / K18 arm on DEV-synth: 22.9
        "deterministic": arm_grid() == g,
    }
    # t_eq rule (suffix keeps fp <= cap): on a monotone FP curve the prefix t_eq is unchanged by the extension,
    # an arm infeasible at 4 becomes feasible, and an FP rise above 4 moves t_eq up (never down)
    def t_eq(fp: list[float], cap: float) -> int | None:
        ok = [i for i in range(len(fp)) if all(f <= cap for f in fp[i:])]
        return ok[0] if ok else None
    fp_mono = [max(0.0, 30.0 - 2.0 * x) for x in g]
    fp_rise = [v if not 6.0 <= x <= 7.0 else 27.0 for x, v in zip(g, fp_mono)]
    checks["monotone_prefix_t_eq_unchanged"] = t_eq(fp_mono[:49], 26.0) == t_eq(fp_mono, 26.0) == g.index(2.0)
    checks["infeasible_at_4_now_feasible"] = t_eq(fp_mono[:49], 10.0) is None and g[t_eq(fp_mono, 10.0)] == 10.0
    checks["rise_above_4_moves_up"] = (t_eq(fp_rise[:49], 26.0) == g.index(2.0)
                                       and g[t_eq(fp_rise, 26.0)] == 7.5)
    for k, v in checks.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    n_ok = sum(map(bool, checks.values()))
    print(f"grid_v01c self-test: {n_ok}/{len(checks)}")
    return 0 if n_ok == len(checks) else 1


if __name__ == "__main__":
    sys.exit(self_test())
