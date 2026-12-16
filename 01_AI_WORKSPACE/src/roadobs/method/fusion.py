"""METHOD VoI / step V-01c-1: fusion of the selected fine ``z = 2`` windows into the coarse ``z_low`` map.

``coord/DECISIONS.md`` AMD-METHOD-V-01c-1, fixed before any fused map is computed on data and before any GPU job.
Every arm of ``value_maps.ARMS`` builds its frame map with the same three steps. Arms differ only by the list of
fine windows they hand in (``value_maps.select_arm(...)["rects"]``, zoomed coordinates at ``z = 2``).

1. **Fine pass** (``fine_pass``): the upstream ``sliding_window_inference`` arithmetic over an arbitrary set of
   model-size windows of the zoomed ``2048 x 4096`` frame. Per window: forward at B = 1, bilinear resize of the
   window logits to the window size, ``+=`` into accumulators (semantic logits, OoD logits, counter). Then divide
   and take ``llr = ood[1] - max_c sem[c] - ood[0]``. **Fusion = the mean of the fine logits over the selected
   windows that cover a pixel**, as upstream does (obligation of AMD-METHOD-V-01a). Windows are summed in raster
   order ``(y0, x0)`` whatever order the selector picked them in. That is the upstream order on the candidate list,
   so on all 276 candidates the result is bit-identical to the D1 oracle ``zoom_oracle.zoom_score(z = 2)``, and on
   any candidate subset it is bit-identical to ``zoom_oracle.windowed_llr`` (both checked). The fixed comparators
   (SAHI, uniform) may start on odd zoomed coordinates; the same arithmetic applies.
2. **Read-back** (``readback``): exactly the one of ``zoom_oracle.zoom_score``: ``F.interpolate(bilinear,
   align_corners=False, antialias=False)`` to the native size, i.e. the 2 x 2 mean at ``z = 2``. A native pixel is
   **fine** iff its read-back reads no uncovered zoomed pixel, i.e. all four children are covered
   (``windows.native_fine_mask``, checked). Non-fine pixels of the read-back are set to NaN so nothing can use them.
3. **Merge** (``fuse``) on the calibrated balanced log-LR scale (``pi == 0``): ``g = e_2 * s_2 + b_2`` on fine
   pixels (``affine@z2`` of V-01b-fit) and ``g = g_c = e_c * s_c + b_c`` elsewhere (``affine_z`` at ``z_low`` of
   H-g1). The coarse score is **replaced**, not averaged, on fine pixels, as the D1 oracle replaces the whole frame.
   One threshold ``t`` (``affine_z`` at ``z = 1`` of ``t*``) applies to the whole fused map, because both scales
   are calibrated to the same balanced log-LR.

An arm with no fine window (``band`` when no candidate touches the band inside the ROI; AMD-METHOD-V-01c-1) runs no
fine pass, returns ``g_c`` exactly and costs ``N_COARSE = 4``.

Parameters (``load_params``) come only from the sha-pinned V-01b-fit result: ``final`` for DEV-real, the fold of
the evaluated city for DEV-synth. Nothing is fitted here.

Multi-arm pass (``fine_pass_multi``): each distinct window of a group of arms is forwarded once, in raster order,
and added to the accumulator of every arm that selected it. For each arm this is the same sequence of additions as
its own ``fine_pass``, so the result is bit-identical with fewer forwards (checked on CPU; on GPU the driver must
re-check it, because it assumes the forward of a given window is deterministic). Memory: one accumulator per arm
over the bounding box of its windows, at most ``(C_sem + C_ood + 1) * 2048 * 4096 * 4`` B (~0.74 GB for 19 + 2
classes). The driver groups the arms to stay inside the vGPU budget.

Score maps stay in memory (AGENTS.md section 1.3). ``self_test()`` runs on CPU with a tiny deterministic stand-in
model (no checkpoint, no data); it reads only the pinned V-01b-fit JSON for the parameter loader.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from roadobs.method import windows as W
from roadobs.method import zoom_oracle as ZO

Rect = tuple[int, int, int, int]

WS: Final[Path] = Path(__file__).resolve().parents[3]
FIT_JSON: Final[Path] = Path("results/method/v01b/METHOD-V-01b-fit.json")
FIT_JSON_SHA256: Final[str] = "4e1ccbec713b95fc39e715acca1e3c902ae377acd6f6b407ee348f26a35042ef"
FOLDS: Final[tuple[str, ...]] = ("frankfurt", "lindau", "munster", "final")
Z_FINE: Final[float] = W.Z_FINE


# --------------------------------------------------------------------------------------
# frozen parameters (V-01b-fit)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MethodParams:
    """All frozen numbers an arm needs for one fold; ``g = e * s + b`` per scale."""

    fold: str
    e_c: float          # affine_z at z_low (H-g1 fit of the fold)
    b_c: float
    e_2: float          # affine@z2 (V-01b-fit of the fold)
    b_2: float
    t: float            # affine_z at z = 1 of t* (calibrated threshold)
    gamma0: float       # sigma(tau) = exp(gamma0 + gamma1 ln tau), ln tau clipped to [ln_tau_min, ln_tau_max]
    gamma1: float
    sigma_bar: float
    ln_tau_min: float
    ln_tau_max: float
    v_h_fallback: float
    source_sha256: str


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_params(fold: str, path: Path = FIT_JSON, expect_sha256: str = FIT_JSON_SHA256) -> MethodParams:
    """Parameters of ``fold`` from the V-01b-fit result; refuses a sha mismatch, a failed fit or a missing field."""
    if fold not in FOLDS:
        raise ValueError(f"unknown fold {fold!r}; expected one of {FOLDS}")
    p = path if path.is_absolute() else WS / path
    sha = sha256_file(p)
    if sha != expect_sha256:
        raise ValueError(f"{p}: sha256 {sha[:12]}... != pin {expect_sha256[:12]}...")
    d = json.loads(p.read_text())
    if d["result"]["status"] != "OK" or d["git_dirty"] is not False:
        raise ValueError(f"{p}: V-01b-fit status {d['result']['status']!r} / git_dirty {d['git_dirty']!r}")
    f = d["result"]["folds"][fold]
    th = f["g_c"]["theta_h_g1"]
    e_c, b_c = float(np.exp(th[0])), float(th[2])
    if not (e_c == f["g_c"]["e"] and b_c == f["g_c"]["b"]):
        raise ValueError(f"{fold}: g_c (e, b) disagree with the H-g1 theta")
    z2 = f["affine_z2"]
    if not (z2["converged"] and float(np.exp(z2["theta"][0])) == z2["e"] and z2["theta"][1] == z2["b"]):
        raise ValueError(f"{fold}: affine@z2 not converged or (e, b) disagree with theta")
    s = f["sigma"]
    vals = dict(fold=fold, e_c=e_c, b_c=b_c, e_2=float(z2["e"]), b_2=float(z2["b"]), t=float(f["t"]),
                gamma0=float(s["gamma0"]), gamma1=float(s["gamma1"]), sigma_bar=float(s["sigma_bar"]),
                ln_tau_min=float(s["ln_tau_min"]), ln_tau_max=float(s["ln_tau_max"]),
                v_h_fallback=float(d["constants"]["V_H_FALLBACK"]), source_sha256=sha)
    if not all(math.isfinite(v) for k, v in vals.items() if isinstance(v, float)) or vals["e_c"] <= 0 \
            or vals["e_2"] <= 0 or vals["ln_tau_min"] > vals["ln_tau_max"]:
        raise ValueError(f"{fold}: invalid parameters {vals}")
    return MethodParams(**vals)


# --------------------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------------------
def canonical_rects(rects: Sequence[Sequence[int]], hw_z: tuple[int, int], window: tuple[int, int]) -> list[Rect]:
    """Validated windows in raster order ``(y0, x0)``; each must be one model window inside the zoomed frame."""
    hz, wz = hw_z
    wh, ww = window
    out: list[Rect] = []
    for r in rects:
        if len(r) != 4 or any(isinstance(v, bool) or int(v) != v for v in r):
            raise ValueError(f"window {r!r} is not 4 integers")
        y0, y1, x0, x1 = (int(v) for v in r)
        if (y1 - y0, x1 - x0) != (wh, ww):
            raise ValueError(f"window {(y0, y1, x0, x1)} is not {wh}x{ww}")
        if not (0 <= y0 and y1 <= hz and 0 <= x0 and x1 <= wz):
            raise ValueError(f"window {(y0, y1, x0, x1)} outside the {hz}x{wz} zoomed frame")
        out.append((y0, y1, x0, x1))
    if len(set(out)) != len(out):
        raise ValueError("duplicate window in the selection")
    return sorted(out, key=lambda q: (q[0], q[2]))


# --------------------------------------------------------------------------------------
# fine pass (torch)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FineZoomed:
    llr_z: Any              # (Hz, Wz) float32, NaN where no selected window covers the pixel
    covered_z: Any          # (Hz, Wz) bool
    n_windows: int          # windows of this arm (= its fine cost)
    rects: tuple[Rect, ...]  # raster order


@dataclass(frozen=True)
class FineNative:
    s2: Any                 # (H, W) float32 read-back llr at z = 2; NaN on non-fine pixels
    fine: Any               # (H, W) bool


class FineAccumulator:
    """Upstream accumulators (semantic logits, OoD logits, counter) over the bounding box of ``rects``."""

    def __init__(self, rects: Sequence[Rect], hw_z: tuple[int, int], n_sem: int, n_ood: int, device: Any):
        import torch

        if not rects:
            raise ValueError("an accumulator needs at least one window")
        self.rects = tuple(rects)
        self._todo = set(self.rects)
        self.hw_z = hw_z
        self.cy0, self.cy1 = min(r[0] for r in rects), max(r[1] for r in rects)
        self.cx0, self.cx1 = min(r[2] for r in rects), max(r[3] for r in rects)
        ch, cw = self.cy1 - self.cy0, self.cx1 - self.cx0
        self.sem = torch.zeros((1, n_sem, ch, cw), device=device).float()
        self.ood = torch.zeros((1, n_ood, ch, cw), device=device).float()
        self.counter = torch.zeros((1, ch, cw), device=device).float()
        self._last: Rect | None = None

    def add(self, rect: Rect, sem_w: Any, ood_w: Any) -> None:
        if rect not in self._todo:
            raise ValueError(f"window {rect} not pending in this accumulator")
        if self._last is not None and (rect[0], rect[2]) < (self._last[0], self._last[2]):
            raise ValueError("windows must be added in raster order")
        self._todo.discard(rect)
        self._last = rect
        i, i_end, j, j_end = rect
        a, a_end, b, b_end = i - self.cy0, i_end - self.cy0, j - self.cx0, j_end - self.cx0
        self.sem[:, :, a:a_end, b:b_end] += sem_w
        self.ood[:, :, a:a_end, b:b_end] += ood_w
        self.counter[:, a:a_end, b:b_end] += 1

    def finalize(self) -> FineZoomed:
        import torch

        if self._todo:
            raise RuntimeError(f"{len(self._todo)} windows never added")
        sem, ood, counter = self.sem, self.ood, self.counter
        sem /= counter.unsqueeze(1)
        ood /= counter.unsqueeze(1)
        idd_max, _ = sem.max(dim=1)
        llr_c = ood[:, 1] - idd_max - ood[:, 0]
        hz, wz = self.hw_z
        llr = torch.full((hz, wz), float("nan"), device=sem.device, dtype=torch.float32)
        covered = torch.zeros((hz, wz), device=sem.device, dtype=torch.bool)
        llr[self.cy0:self.cy1, self.cx0:self.cx1] = llr_c[0]
        covered[self.cy0:self.cy1, self.cx0:self.cx1] = counter[0] > 0
        llr[~covered] = float("nan")
        del self.sem, self.ood, self.counter
        return FineZoomed(llr_z=llr, covered_z=covered, n_windows=len(self.rects), rects=self.rects)


def zoomed_input(runner: Any, image_rgb: np.ndarray, z: float = Z_FINE) -> Any:
    """``(1, 3, Hz, Wz)`` normalised zoomed frame on the runner device, exactly as ``zoom_oracle.zoom_score``."""
    import torch

    if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"expected HxWx3 uint8 RGB, got {image_rgb.dtype} {image_rgb.shape}")
    img_z = ZO.rescale_image(image_rgb, z)
    if img_z.shape[:2] != ZO.zoom_hw(image_rgb.shape[0], image_rgb.shape[1], z):
        raise RuntimeError("rescaled frame has the wrong size")
    with torch.inference_mode():
        return runner.transform(image=img_z)["image"].unsqueeze(0).to(runner.device)


def _forward_window(runner: Any, x_z: Any, rect: Rect) -> tuple[Any, Any]:
    import torch.nn.functional as F

    i, i_end, j, j_end = rect
    out = runner.model(x_z[:, :, i:i_end, j:j_end], return_seg=True, return_ood=True)
    size = (i_end - i, j_end - j)
    sem = F.interpolate(out.sem_seg, size=size, mode="bilinear", align_corners=False)
    ood = F.interpolate(out.ood_score, size=size, mode="bilinear", align_corners=False)
    del out
    return sem, ood


def fine_pass_multi(runner: Any, x_z: Any, arm_rects: Mapping[str, Sequence[Sequence[int]]]
                    ) -> tuple[dict[str, FineZoomed | None], int]:
    """Fine pass of several arms sharing forwards: ``({arm: FineZoomed or None if no window}, n_forward)``."""
    import torch

    hw_z = (int(x_z.shape[2]), int(x_z.shape[3]))
    n_ood = int(runner.model.hparams.MODEL.OOD_HEAD.NUM_CLASSES)
    canon = {a: canonical_rects(r, hw_z, runner.window) for a, r in arm_rects.items()}
    union = sorted({q for rs in canon.values() for q in rs}, key=lambda q: (q[0], q[2]))
    users: dict[Rect, list[str]] = {q: [] for q in union}
    for a, rs in canon.items():
        for q in rs:
            users[q].append(a)
    out: dict[str, FineZoomed | None] = {a: None for a in canon}
    if not union:
        return out, 0
    with torch.inference_mode():
        acc = {a: FineAccumulator(rs, hw_z, runner.num_classes, n_ood, x_z.device) for a, rs in canon.items() if rs}
        runner._n_forward = 0
        for q in union:
            sem, ood = _forward_window(runner, x_z, q)
            for a in users[q]:
                acc[a].add(q, sem, ood)
            del sem, ood
        n_fwd = int(runner._n_forward)
        if n_fwd != len(union):
            raise RuntimeError(f"{n_fwd} forward calls != {len(union)} distinct windows")
        for a, ac in acc.items():
            out[a] = ac.finalize()
    return out, n_fwd


def fine_pass(runner: Any, x_z: Any, rects: Sequence[Sequence[int]]) -> FineZoomed | None:
    """Fine pass of one arm; ``None`` (and no forward) when the arm selected no window."""
    res, n_fwd = fine_pass_multi(runner, x_z, {"arm": rects})
    fz = res["arm"]
    if (fz.n_windows if fz is not None else 0) != n_fwd:
        raise RuntimeError("single-arm forward count mismatch")
    return fz


def readback(fz: FineZoomed, hw: tuple[int, int]) -> FineNative:
    """Native read-back of a fine pass, exactly as ``zoom_oracle.zoom_score``; NaN on non-fine pixels."""
    import torch
    import torch.nn.functional as F

    h, w = hw
    if tuple(fz.llr_z.shape) != ZO.zoom_hw(h, w, Z_FINE):
        raise ValueError(f"zoomed map {tuple(fz.llr_z.shape)} is not z = 2 of {hw}")
    with torch.inference_mode():
        cov = fz.covered_z
        fill = fz.llr_z[cov].min()
        src = torch.where(cov, fz.llr_z, fill)
        s2 = F.interpolate(src[None, None], size=(h, w), mode="bilinear", align_corners=False,
                           antialias=False)[0, 0]
        touched = F.interpolate((~cov).float()[None, None], size=(h, w), mode="bilinear", align_corners=False,
                                antialias=False)[0, 0] > 0
        fine = ~touched
        s2 = torch.where(fine, s2, torch.full_like(s2, float("nan")))
        if not bool(torch.isfinite(s2[fine]).all()):
            raise FloatingPointError("non-finite fine read-back")
    return FineNative(s2=s2, fine=fine)


# --------------------------------------------------------------------------------------
# calibrated merge (numpy, float64)
# --------------------------------------------------------------------------------------
def calibrate(s: Any, e: float, b: float) -> np.ndarray:
    """``e * s + b`` in float64 (same expression as ``g_calib.g_value`` for ``affine_z``)."""
    a = s.detach().cpu().numpy() if hasattr(s, "detach") else np.asarray(s)
    return float(e) * a.astype(np.float64) + float(b)


def coarse_map(s_c: Any, params: MethodParams) -> np.ndarray:
    """``g_c``: calibrated coarse map from the native ``z_low`` llr; finite or raises."""
    g = calibrate(s_c, params.e_c, params.b_c)
    if g.ndim != 2 or not np.isfinite(g).all():
        raise ValueError("coarse llr must be a finite 2-D map")
    return g


def fuse(g_c: np.ndarray, fn: FineNative | None, params: MethodParams) -> tuple[np.ndarray, np.ndarray]:
    """``(g, fine)``: ``e_2 * s_2 + b_2`` on fine pixels, ``g_c`` elsewhere; ``fn=None`` -> ``(g_c copy, all False)``."""
    g_c = np.asarray(g_c)
    if g_c.dtype != np.float64 or g_c.ndim != 2 or not np.isfinite(g_c).all():
        raise ValueError("g_c must be a finite float64 2-D map")
    if fn is None:
        return g_c.copy(), np.zeros(g_c.shape, dtype=bool)
    fine = fn.fine.detach().cpu().numpy() if hasattr(fn.fine, "detach") else np.asarray(fn.fine)
    if fine.shape != g_c.shape:
        raise ValueError(f"fine mask {fine.shape} != coarse map {g_c.shape}")
    s2 = fn.s2.detach().cpu().numpy() if hasattr(fn.s2, "detach") else np.asarray(fn.s2)
    g = g_c.copy()
    g[fine] = float(params.e_2) * s2[fine].astype(np.float64) + float(params.b_2)
    if not np.isfinite(g).all():
        raise FloatingPointError("non-finite fused map")
    return g, fine


@dataclass(frozen=True)
class ArmMap:
    g: np.ndarray           # (H, W) float64 fused calibrated map
    fine: np.ndarray        # (H, W) bool fine-covered native pixels
    n_fine_windows: int
    cost: int               # N_COARSE + n_fine_windows (forward calls of this arm when deployed alone)


def arm_maps(runner: Any, x_z: Any, g_c: np.ndarray, arm_rects: Mapping[str, Sequence[Sequence[int]]],
             params: MethodParams) -> tuple[dict[str, ArmMap], int]:
    """Fused maps of a group of arms sharing the fine forwards: ``({arm: ArmMap}, n_forward_shared)``."""
    for a, r in arm_rects.items():
        W.arm_cost(len(r))   # budget check before any forward
    fz, n_fwd = fine_pass_multi(runner, x_z, arm_rects)
    hw = g_c.shape
    out: dict[str, ArmMap] = {}
    for a, z in fz.items():
        g, fine = fuse(g_c, None if z is None else readback(z, hw), params)
        n = 0 if z is None else z.n_windows
        out[a] = ArmMap(g=g, fine=fine, n_fine_windows=n, cost=W.arm_cost(n))
    return out, n_fwd


# --------------------------------------------------------------------------------------
# self-test (CPU, tiny stand-in model, no checkpoint, no data)
# --------------------------------------------------------------------------------------
class _Stub:
    """Stand-in for ``UEMDDRunner``: same attributes the fine pass and ``zoom_oracle`` use."""

    def __init__(self, n_sem: int = 5, window: tuple[int, int] = (26, 52), stride: tuple[int, int] = (14, 14)):
        import types

        import torch

        g = torch.Generator().manual_seed(0)

        class _Net(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(3, n_sem + 2, 5, stride=2, padding=2)
                with torch.no_grad():
                    self.conv.weight.copy_(torch.randn(self.conv.weight.shape, generator=g) * 0.4)
                    self.conv.bias.copy_(torch.randn(self.conv.bias.shape, generator=g))
                self.hparams = types.SimpleNamespace(
                    MODEL=types.SimpleNamespace(OOD_HEAD=types.SimpleNamespace(NUM_CLASSES=2)))

            def forward(self, x: Any, return_seg: bool = True, return_ood: bool = True) -> Any:
                y = torch.tanh(self.conv(x)) * 3.0
                return types.SimpleNamespace(sem_seg=y[:, :n_sem], ood_score=y[:, n_sem:])

        self.model = _Net().eval()
        self.window, self.stride, self.num_classes = window, stride, n_sem
        self.device = torch.device("cpu")
        self._n_forward = 0
        self.model.register_forward_pre_hook(self._count_forward)
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        self.transform = lambda image: {"image": (torch.from_numpy(image).permute(2, 0, 1).float() / 255.0 - mean) / std}

    def _count_forward(self, _m: Any, _a: Any) -> None:
        self._n_forward += 1


def _ref_llr(runner: _Stub, x_z: Any, rects: Sequence[Rect]) -> tuple[np.ndarray, np.ndarray]:
    """Independent float64 reference: per-pixel mean of the window logits, then the llr (no accumulator code)."""
    import torch

    hz, wz = int(x_z.shape[2]), int(x_z.shape[3])
    s_sum = np.zeros((runner.num_classes, hz, wz))
    o_sum = np.zeros((2, hz, wz))
    cnt = np.zeros((hz, wz))
    with torch.inference_mode():
        for q in rects:
            sem, ood = _forward_window(runner, x_z, q)
            y0, y1, x0, x1 = q
            s_sum[:, y0:y1, x0:x1] += sem[0].double().numpy()
            o_sum[:, y0:y1, x0:x1] += ood[0].double().numpy()
            cnt[y0:y1, x0:x1] += 1
    cov = cnt > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        s, o = s_sum / cnt, o_sum / cnt
    llr = np.where(cov, o[1] - s.max(axis=0) - o[0], np.nan)
    return llr, cov


def self_test() -> dict[str, Any]:
    import tempfile

    import torch

    from roadobs.inference.uem_dd import upstream_windows
    from roadobs.method import g_maps as GM

    torch.set_num_threads(1)
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    rng = np.random.default_rng(31)
    r = _Stub()
    h, w = 64, 128
    hz, wz = 2 * h, 2 * w
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    x_z = zoomed_input(r, img)
    cands = upstream_windows(hz, wz, r.window, r.stride)
    info["n_candidates"] = len(cands)

    # 1. all candidates, shuffled -> bit-identical to the D1 oracle zoom_score(z = 2)
    perm = [cands[k] for k in rng.permutation(len(cands))]
    checks["canonical_order_is_upstream"] = canonical_rects(perm, (hz, wz), r.window) == list(cands)
    fz_all = fine_pass(r, x_z, perm)
    fn_all = readback(fz_all, (h, w))
    zs = ZO.zoom_score(r, img, 2.0)
    checks["full_eq_zoom_oracle"] = bool(fn_all.fine.all()) and torch.equal(fn_all.s2, zs.llr)
    checks["full_forward_count"] = fz_all.n_windows == len(cands) == zs.n_windows

    # 2. random candidate subset, shuffled -> bit-identical to zoom_oracle.windowed_llr
    sub = sorted(rng.choice(len(cands), 23, replace=False).tolist())
    fz_s = fine_pass(r, x_z, [cands[k] for k in rng.permutation(sub)])
    with torch.inference_mode():
        llr_ref, cov_ref, n_ref = ZO.windowed_llr(r, x_z, (hz, wz), sub)
    checks["subset_eq_windowed_llr"] = (torch.equal(fz_s.covered_z, cov_ref) and
                                        torch.equal(fz_s.llr_z[cov_ref], llr_ref[cov_ref]) and n_ref == 23)

    # 3. ROI-exact z = 2 (the V-01b capture that fitted affine@z2) == the full fine pass on the ROI
    lab = np.full((h, w), 255, np.uint8)
    lab[30:58, 20:100] = 0
    lab[40:44, 50:54] = 1
    zr = ZO.zoom_score(r, img, 2.0, roi_label=lab)
    roi = torch.from_numpy(lab != 255)
    checks["roi_exact_eq_full"] = torch.equal(zr.llr[roi], fn_all.s2[roi])

    # 4. odd-start windows (SAHI / uniform style): fine mask == windows.native_fine_mask; values == float64 reference
    odd = [(1, 27, 3, 55), (15, 41, 47, 99), (101, 127, 203, 255), (60, 86, 0, 52), (61, 87, 41, 93)]
    fz_o = fine_pass(r, x_z, odd)
    fn_o = readback(fz_o, (h, w))
    checks["odd_fine_mask_eq_windows"] = bool(np.array_equal(fn_o.fine.numpy(), W.native_fine_mask(odd, 2.0, h, w)))
    ref, cov = _ref_llr(r, x_z, canonical_rects(odd, (hz, wz), r.window))
    got = fz_o.llr_z.double().numpy()
    err = float(np.max(np.abs(got[cov] - ref[cov])))
    info["odd_max_abs_err_vs_float64_ref"] = err
    checks["odd_values_eq_reference"] = bool(np.array_equal(cov, fz_o.covered_z.numpy()) and err < 1e-5)
    checks["nonfine_is_nan"] = bool(torch.isnan(fn_o.s2[~fn_o.fine]).all() and torch.isfinite(fn_o.s2[fn_o.fine]).all())
    checks["partial_children_not_fine"] = (not bool(fn_o.fine[0, 0])) and bool(fn_o.fine[1, 2]) \
        and not bool(fn_o.fine[0, 2]) and not bool(fn_o.fine[1, 1])   # rect rows 1..26 / cols 3..54 zoomed

    # 5. order invariance and determinism
    fz_rev = fine_pass(r, x_z, list(reversed(odd)))
    checks["order_invariant"] = torch.equal(torch.nan_to_num(fz_rev.llr_z, nan=7.0), torch.nan_to_num(fz_o.llr_z, nan=7.0))
    fz_again = fine_pass(r, x_z, perm)
    checks["deterministic"] = torch.equal(fz_again.llr_z, fz_all.llr_z)

    # 6. shared-forward multi-arm pass == per-arm passes, with fewer forwards
    arms = {"a": [cands[k] for k in sub], "b": odd + [cands[k] for k in sub[:5]], "c": [], "d": [cands[0]]}
    multi, n_multi = fine_pass_multi(r, x_z, arms)
    same = True
    for a, rs in arms.items():
        single = fine_pass(r, x_z, rs)
        if single is None or multi[a] is None:
            same &= single is None and multi[a] is None
        else:
            same &= torch.equal(torch.nan_to_num(single.llr_z, nan=7.0), torch.nan_to_num(multi[a].llr_z, nan=7.0)) \
                and torch.equal(single.covered_z, multi[a].covered_z)
    n_union = len({q for rs in arms.values() for q in rs})
    info["multi_forwards"] = {"shared": n_multi, "sum_of_arms": sum(len(v) for v in arms.values()), "union": n_union}
    checks["multi_eq_single"] = bool(same)
    checks["multi_forward_count"] = n_multi == n_union < sum(len(v) for v in arms.values())

    # 7. calibrated merge: g_maps identity, replacement on fine pixels, coarse elsewhere
    params = MethodParams(fold="synthetic", e_c=float(np.exp(-0.5288)), b_c=4.2748, e_2=float(np.exp(-0.2032)),
                          b_2=2.9046, t=0.9345, gamma0=1.575, gamma1=0.024, sigma_bar=5.06, ln_tau_min=-0.45,
                          ln_tau_max=2.49, v_h_fallback=415.76, source_sha256="")
    s_c = torch.from_numpy(rng.normal(-6.0, 4.0, (h, w)).astype(np.float32))
    g_c = coarse_map(s_c, params)
    l0 = np.zeros(h)
    checks["g_c_eq_g_maps"] = bool(np.array_equal(
        g_c, GM.calibrated_map(s_c.numpy(), "affine_z", [-0.5288, 0.0, 4.2748, 0.0], l0, 0, 2)))
    g, fine = fuse(g_c, fn_o, params)
    g2_ref = GM.calibrated_map(np.nan_to_num(fn_o.s2.numpy()), "affine_z", [-0.2032, 2.9046], l0, 0, 1)
    checks["fuse_fine_eq_affine_z2"] = bool(np.array_equal(g[fine], g2_ref[fine]) and fine.sum() > 0)
    checks["fuse_coarse_elsewhere"] = bool(np.array_equal(g[~fine], g_c[~fine]) and (~fine).sum() > 0)
    gf, ff = fuse(g_c, fn_all, params)
    checks["fuse_full_is_z2"] = bool(ff.all() and np.array_equal(gf, calibrate(zs.llr, params.e_2, params.b_2)))

    # 8. arm with no fine window: no forward, g_c exactly, cost N_COARSE
    r._n_forward = 0
    am, n0 = arm_maps(r, x_z, g_c, {"band": []}, params)
    checks["empty_arm_is_coarse"] = (n0 == 0 and r._n_forward == 0 and np.array_equal(am["band"].g, g_c)
                                     and not am["band"].fine.any() and am["band"].cost == W.N_COARSE
                                     and am["band"].g is not g_c)

    # 9. arm_maps: cost accounting, shared forwards, budget refused before any forward
    am2, n2 = arm_maps(r, x_z, g_c, {"a": arms["a"], "b": arms["b"]}, params)
    checks["arm_maps_cost"] = (am2["a"].cost == W.N_COARSE + 23 and am2["b"].n_fine_windows == 10
                               and n2 == len(set(arms["a"]) | set(arms["b"])))
    checks["arm_maps_eq_fuse"] = bool(np.array_equal(am2["b"].g, fuse(g_c, readback(multi["b"], (h, w)), params)[0]))
    r._n_forward = 0
    try:
        arm_maps(r, x_z, g_c, {"over": cands[:W.K_MAX + 1]}, params)
        checks["budget_refused"] = False
    except ValueError:
        checks["budget_refused"] = r._n_forward == 0
    checks["budget_k41_ok"] = arm_maps(r, x_z, g_c, {"k41": cands[:W.K_MAX]}, params)[0]["k41"].cost == W.B_BUDGET

    # 10. validation
    bad_sets = {"wrong_size": [(0, 25, 0, 52)], "outside": [(103, 129, 0, 52)], "negative": [(-1, 25, 0, 52)],
                "duplicate": [cands[3], cands[3]], "non_int": [(0.5, 26.5, 0, 52)], "bool": [(True, 27, 0, 52)]}
    for name, bs in bad_sets.items():
        try:
            fine_pass(r, x_z, bs)
            checks[f"refuses_{name}"] = False
        except ValueError:
            checks[f"refuses_{name}"] = True
    for name, gg in {"nan_g_c": np.where(np.eye(h, w, dtype=bool), np.nan, g_c), "f32_g_c": g_c.astype(np.float32),
                     "shape_g_c": g_c[:-1]}.items():
        try:
            fuse(gg, fn_o, params)
            checks[f"refuses_{name}"] = False
        except ValueError:
            checks[f"refuses_{name}"] = True
    try:
        readback(fz_o, (h + 1, w))
        checks["refuses_readback_size"] = False
    except ValueError:
        checks["refuses_readback_size"] = True

    # 11. real geometry (1024 x 2048 -> 2048 x 4096): the read-back mask == windows.native_fine_mask for the fixed
    #     comparators (odd starts) and a candidate subset; canonical order of the 276 candidates == upstream order
    H, Wd = W.H_IMG, W.W_IMG
    real = {"uniform_K41": W.uniform_windows(W.K_MAX), "sahi": W.sahi_windows(),
            "uniform_K18": W.uniform_windows(18), "cand_sub": [W.candidate_windows(2.0)[k] for k in range(0, 276, 7)]}
    ok_real = True
    for name, rs in real.items():
        cov_z = torch.from_numpy(W.zoomed_coverage(rs, 2.0) > 0)
        fzr = FineZoomed(llr_z=torch.where(cov_z, torch.zeros(cov_z.shape), torch.full(cov_z.shape, float("nan"))),
                         covered_z=cov_z, n_windows=len(rs), rects=tuple(rs))
        m = readback(fzr, (H, Wd)).fine.numpy()
        ok_real &= bool(np.array_equal(m, W.native_fine_mask(rs, 2.0)))
        info[f"real_fine_frac_{name}"] = float(m.mean())
    checks["real_geometry_masks"] = ok_real
    c276 = W.candidate_windows(2.0)
    checks["real_canonical_is_upstream"] = canonical_rects(c276[::-1], (2 * H, 2 * Wd), W.WINDOW) == list(c276)

    # 12. parameter loader: the pinned V-01b-fit result
    try:
        pf = load_params("final")
        d = json.loads((WS / FIT_JSON).read_text())["result"]["folds"]
        checks["params_final"] = (pf.e_2 == d["final"]["affine_z2"]["e"] and pf.b_2 == d["final"]["affine_z2"]["b"]
                                  and pf.t == d["final"]["t"] and pf.e_c == d["final"]["g_c"]["e"]
                                  and pf.sigma_bar == d["final"]["sigma"]["sigma_bar"]
                                  and abs(pf.t - 0.93449) < 5e-6 and abs(pf.e_2 - 0.816) < 5e-4
                                  and abs(pf.b_2 - 2.905) < 5e-4 and pf.v_h_fallback == 415.76029962546824)
        folds = {f: load_params(f) for f in FOLDS}
        checks["params_folds_distinct"] = len({(p.e_2, p.b_2, p.t) for p in folds.values()}) == 4
        info["params_final"] = {k: v for k, v in pf.__dict__.items() if k != "source_sha256"}
        try:
            load_params("paris")
            checks["params_unknown_fold_refused"] = False
        except ValueError:
            checks["params_unknown_fold_refused"] = True
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "fit.json"
            tp.write_text((WS / FIT_JSON).read_text().replace('"status": "OK"', '"status": "OK" '))
            try:
                load_params("final", path=tp)
                checks["params_sha_refused"] = False
            except ValueError:
                checks["params_sha_refused"] = True
    except FileNotFoundError as e:   # the result is git-ignored; a fresh clone has no copy
        info["params_missing"] = str(e)
        checks["params_final"] = False

    checks = {k: bool(v) for k, v in checks.items()}
    return {"ok": all(checks.values()), "n_checks": len(checks), "n_pass": int(sum(checks.values())),
            "checks": checks, "info": info}


if __name__ == "__main__":  # pragma: no cover
    res = self_test()
    print(json.dumps(res, indent=1, default=float))
    raise SystemExit(0 if res["ok"] else 1)
