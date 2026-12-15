"""G2 / D1 Oracle-Resolution: frozen UEM D-D on a z-times rescaled frame, read back at native resolution.

Pipeline for one frame (H, W) and zoom ``z``:

1. ``cv2.resize`` of the uint8 RGB frame to ``(Hz, Wz) = (round(z*H), round(z*W))``: ``INTER_LINEAR`` for z > 1,
   ``INTER_AREA`` for z < 1, identity for z == 1. The input stays uint8, so the model sees an ordinary image.
2. The upstream transform (ImageNet normalisation) and the **same** sliding window as UEM D-D (518x1036, stride
   140) over the zoomed frame. The model, weights and window size are unchanged. Only the pixels/metre change.
3. ``llr = ood[1] - max_c sem_seg[c] - ood[0]`` at (Hz, Wz), read back to (H, W) with
   ``F.interpolate(bilinear, align_corners=False, antialias=False)``. At exactly z = 2 this is the 2x2 mean.

Window subsets (needed for exact cost reduction now and for VoI later). ``windowed_llr`` replays the upstream
``OoDSegmentationModel.sliding_window_inference`` loop over a *subset* of the upstream window list, in upstream
order, with the same per-window ops (forward at B=1, bilinear resize of the window logits, ``+=`` into
accumulators, ``counter += 1``, then divide). The summands and their order are unchanged for every pixel whose
covering windows are all selected, so its value is bit-identical to the full loop. ``roi_window_subset`` selects
every window that intersects the zoomed bounding box of the evaluated ROI (``label != 255``), dilated by the
support of the bilinear read-back. Every evaluated native pixel is therefore exact.

Use of GT here: the ROI is used **only** to skip windows whose output the evaluator discards (the official
instancer zeroes ``label == 255`` and pixel metrics use ``label < 255``). It never changes an evaluated value,
which ``scripts/g2_d1_zoom_smoke.py`` checks on GPU (max |delta| == 0 on the ROI). It is an oracle-diagnostic cost
shortcut, NOT a method input. Native pixels outside the ROI whose read-back touches non-computed zoomed pixels
are filled with a finite sentinel (min of the computed llr) and counted.

Score maps stay in memory (AGENTS.md section 1.3).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from roadobs.inference.uem_dd import UEMDDRunner, check_window_geometry, upstream_windows

LABEL_VOID: Final[int] = 255
READBACK_MARGIN_PX: Final[int] = 2  # bilinear read-back reads rows floor(s*(y+.5)-.5) .. +1; margin 2 is safe


# --------------------------------------------------------------------------------------
# pure geometry (no torch)
# --------------------------------------------------------------------------------------
def zoom_hw(h: int, w: int, z: float) -> tuple[int, int]:
    if not (z > 0 and math.isfinite(z)):
        raise ValueError(f"zoom must be a positive finite number, got {z}")
    return int(round(z * h)), int(round(z * w))


def roi_bbox(label: np.ndarray, void: int = LABEL_VOID) -> tuple[int, int, int, int]:
    """Half-open bbox ``(y0, y1, x0, x1)`` of the evaluated pixels ``label != void``."""
    ys = np.flatnonzero((label != void).any(axis=1))
    xs = np.flatnonzero((label != void).any(axis=0))
    if ys.size == 0:
        raise ValueError("empty ROI (all pixels are void)")
    return int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1


def readback_bbox(bbox: tuple[int, int, int, int], hw: tuple[int, int], hw_z: tuple[int, int],
                  margin: int = READBACK_MARGIN_PX) -> tuple[int, int, int, int]:
    """Zoomed-frame bbox containing every pixel the bilinear read-back reads for native pixels in ``bbox``."""
    (y0, y1, x0, x1), (h, w), (hz, wz) = bbox, hw, hw_z
    sy, sx = hz / h, wz / w
    return (max(0, math.floor(y0 * sy) - margin), min(hz, math.ceil(y1 * sy) + margin),
            max(0, math.floor(x0 * sx) - margin), min(wz, math.ceil(x1 * sx) + margin))


def windows_intersecting(windows: Sequence[tuple[int, int, int, int]], bbox: tuple[int, int, int, int]) -> list[int]:
    """Indices (upstream order) of windows ``(i, i_end, j, j_end)`` that intersect the half-open ``bbox``."""
    y0, y1, x0, x1 = bbox
    return [k for k, (i, i_end, j, j_end) in enumerate(windows) if i < y1 and i_end > y0 and j < x1 and j_end > x0]


def roi_window_subset(label: np.ndarray, z: float, window: tuple[int, int], stride: tuple[int, int]
                      ) -> tuple[list[int], int, tuple[int, int, int, int]]:
    """``(selected window indices, n_windows_full, zoomed read-back bbox)`` for exact scores on the ROI at zoom z."""
    h, w = label.shape
    hz, wz = zoom_hw(h, w, z)
    wins = upstream_windows(hz, wz, window, stride)
    bb_z = readback_bbox(roi_bbox(label), (h, w), (hz, wz))
    return windows_intersecting(wins, bb_z), len(wins), bb_z


# --------------------------------------------------------------------------------------
# inference
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ZoomScores:
    llr: Any                    # (H, W) float32 torch tensor on the runner device, native resolution, finite
    z: float
    hw_zoom: tuple[int, int]
    n_windows: int              # forward calls actually run
    n_windows_full: int         # upstream window count at the zoomed size (exhaustive cost)
    n_filled_native: int        # native pixels filled with the sentinel (read-back touched non-computed pixels)
    n_filled_in_roi: int        # must be 0 whenever a ROI label is given (checked, raises otherwise)
    sem_argmax: Any = None      # optional (H, W) uint8 predicted trainId map (only when return_sem_argmax=True)


def rescale_image(image_rgb: np.ndarray, z: float) -> np.ndarray:
    import cv2

    h, w = image_rgb.shape[:2]
    hz, wz = zoom_hw(h, w, z)
    if (hz, wz) == (h, w):
        return image_rgb
    interp = cv2.INTER_LINEAR if z > 1 else cv2.INTER_AREA
    return cv2.resize(image_rgb, (wz, hz), interpolation=interp)


def _windowed_forward(runner: UEMDDRunner, x: Any, hw: tuple[int, int], selected: Sequence[int],
                      *, need_sem: bool = False) -> tuple[Any, Any, int, Any]:
    """Replay of upstream ``sliding_window_inference`` restricted to ``selected`` (indices into the upstream list)."""
    import torch
    import torch.nn.functional as F

    h, w = hw
    wins = upstream_windows(h, w, runner.window, runner.stride)
    sel = sorted(set(int(k) for k in selected))
    if not sel or sel[0] < 0 or sel[-1] >= len(wins):
        raise ValueError(f"window subset {sel[:5]}... invalid for {len(wins)} windows")
    cy0 = min(wins[k][0] for k in sel)
    cy1 = max(wins[k][1] for k in sel)
    cx0 = min(wins[k][2] for k in sel)
    cx1 = max(wins[k][3] for k in sel)
    ch, cw = cy1 - cy0, cx1 - cx0
    wh, ww = runner.window
    model = runner.model
    n_ood = int(model.hparams.MODEL.OOD_HEAD.NUM_CLASSES)

    sem = torch.zeros((1, runner.num_classes, ch, cw), device=x.device).float()
    ood = torch.zeros((1, n_ood, ch, cw), device=x.device).float()
    counter = torch.zeros((1, ch, cw), device=x.device).float()
    runner._n_forward = 0
    for k in sel:
        i, i_end, j, j_end = wins[k]
        x_window = x[:, :, i:i_end, j:j_end]
        out = model(x_window, return_seg=True, return_ood=True)
        a, a_end, b, b_end = i - cy0, i_end - cy0, j - cx0, j_end - cx0
        sem[:, :, a:a_end, b:b_end] += F.interpolate(out.sem_seg, size=(wh, ww), mode="bilinear",
                                                     align_corners=False)
        ood[:, :, a:a_end, b:b_end] += F.interpolate(out.ood_score, size=(wh, ww), mode="bilinear",
                                                     align_corners=False)
        counter[:, a:a_end, b:b_end] += 1
        del out
    n_fwd = runner._n_forward
    if n_fwd != len(sel):
        raise RuntimeError(f"{n_fwd} forward calls != {len(sel)} selected windows")
    sem /= counter.unsqueeze(1)
    ood /= counter.unsqueeze(1)
    idd_max, argmax_c = sem.max(dim=1)
    llr_c = ood[:, 1] - idd_max - ood[:, 0]
    sem_argmax = None
    if need_sem:
        sem_argmax = torch.full((h, w), 255, device=x.device, dtype=torch.uint8)
        sem_argmax[cy0:cy1, cx0:cx1] = argmax_c[0].to(torch.uint8)
    del sem, ood, idd_max, argmax_c

    llr = torch.full((h, w), float("nan"), device=x.device, dtype=torch.float32)
    covered = torch.zeros((h, w), device=x.device, dtype=torch.bool)
    llr[cy0:cy1, cx0:cx1] = llr_c[0]
    covered[cy0:cy1, cx0:cx1] = counter[0] > 0
    llr[~covered] = float("nan")
    if sem_argmax is not None:
        sem_argmax[~covered] = 255
    return llr, covered, n_fwd, sem_argmax


def windowed_llr(runner: UEMDDRunner, x: Any, hw: tuple[int, int], selected: Sequence[int]) -> tuple[Any, Any, int]:
    """Replay of upstream ``sliding_window_inference`` restricted to ``selected`` (indices into the upstream list).

    Returns ``(llr (H, W) float32 with NaN where no window was run, covered (H, W) bool, n_forward)``.
    Accumulators span only the union bbox of the selected windows (``canvas``); per-pixel arithmetic is unchanged.
    """
    llr, covered, n_fwd, _ = _windowed_forward(runner, x, hw, selected, need_sem=False)
    return llr, covered, n_fwd


def zoom_score(runner: UEMDDRunner, image_rgb: np.ndarray, z: float, *, roi_label: np.ndarray | None = None,
               return_sem_argmax: bool = False) -> ZoomScores:
    """UEM D-D llr at zoom ``z``, read back at native resolution.

    ``roi_label=None`` runs every upstream window of the zoomed frame (exhaustive oracle). With a label, only the
    windows needed for the ROI are run (exact on ``label != 255``, see module docstring).
    """
    import torch
    import torch.nn.functional as F

    if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"expected HxWx3 uint8 RGB, got {image_rgb.dtype} {image_rgb.shape}")
    h, w = image_rgb.shape[:2]
    img_z = rescale_image(image_rgb, z)
    hz, wz = img_z.shape[:2]
    if (hz, wz) != zoom_hw(h, w, z):
        raise RuntimeError(f"rescaled frame {hz}x{wz} != {zoom_hw(h, w, z)}")
    if return_sem_argmax and (roi_label is not None or (hz, wz) != (h, w)):
        raise ValueError("return_sem_argmax requires exhaustive z == 1.0 (native resolution, full coverage)")
    n_full = check_window_geometry(hz, wz, runner.window, runner.stride)
    if roi_label is None:
        selected = list(range(n_full))
    else:
        if roi_label.shape != (h, w):
            raise ValueError(f"label {roi_label.shape} != image {(h, w)}")
        selected, n_full_chk, _ = roi_window_subset(roi_label, z, runner.window, runner.stride)
        if n_full_chk != n_full:
            raise RuntimeError("window count mismatch between geometry check and ROI subset")

    with torch.inference_mode():
        x = runner.transform(image=img_z)["image"].unsqueeze(0).to(runner.device)
        llr_z, covered_z, n_fwd, sem_argmax = _windowed_forward(
            runner, x, (hz, wz), selected, need_sem=return_sem_argmax)
        del x
        if (hz, wz) == (h, w):
            llr = llr_z
            touched = ~covered_z
        else:
            fill = llr_z[covered_z].min()
            src = torch.where(covered_z, llr_z, fill)
            llr = F.interpolate(src[None, None], size=(h, w), mode="bilinear", align_corners=False,
                                antialias=False)[0, 0]
            touched = F.interpolate((~covered_z).float()[None, None], size=(h, w), mode="bilinear",
                                    align_corners=False, antialias=False)[0, 0] > 0
        if bool(touched.any()):
            llr = torch.where(touched, llr[~touched].min() if bool((~touched).any()) else llr.nan_to_num(), llr)
        n_filled = int(touched.sum())
        n_filled_roi = 0
        if roi_label is not None:
            roi_t = torch.from_numpy(roi_label != LABEL_VOID).to(llr.device)
            n_filled_roi = int((touched & roi_t).sum())
            if n_filled_roi:
                raise RuntimeError(f"{n_filled_roi} ROI pixels read non-computed zoomed pixels (subset not exact)")
        elif n_filled:
            raise RuntimeError(f"exhaustive zoom left {n_filled} native pixels uncovered")
        if tuple(llr.shape) != (h, w) or llr.dtype != torch.float32 or not bool(torch.isfinite(llr).all()):
            raise FloatingPointError(f"llr read-back invalid: shape {tuple(llr.shape)} dtype {llr.dtype}")
    return ZoomScores(llr=llr, z=float(z), hw_zoom=(hz, wz), n_windows=n_fwd, n_windows_full=n_full,
                      n_filled_native=n_filled, n_filled_in_roi=n_filled_roi, sem_argmax=sem_argmax)
