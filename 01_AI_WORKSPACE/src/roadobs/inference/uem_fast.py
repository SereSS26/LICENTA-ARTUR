"""DEC-008 "fast GPU mode" for UEM D-D: batched sliding windows (+ optional SDPA attention), parity-gated.

``uem_dd.py`` stays untouched (its SHA is pinned by ``method_v01c_abab.py``); this module only re-orders *how* the
upstream windows are fed to the unchanged ``OoDSegmentationModel.forward``:

* ``score_batched(runner, img, window_batch=k)`` - the exact upstream window list (``upstream_windows``, h-outer /
  w-inner) is cut into chunks of ``k`` windows, each chunk is one ``model(x_chunk)`` call (UEM D-D is DINOv2 + linear
  heads, every op is per-sample: no MSDeformAttn, no batch-coupled norm in eval), and the per-window outputs are
  bilinearly resized and accumulated **in upstream order** into the same fp32 buffers, then divided by the same
  counter. With ``k=1`` this is the upstream loop re-implemented; ``k>1`` differs only by GEMM rounding.
* ``install_sdpa(model)`` - process-local swap of the 12 DINOv2 ``Attention.forward`` instances (no file edits) to
  ``F.scaled_dot_product_attention`` (no materialised N x N fp32 matrix). Numerically ~1e-6 relative; parity-gated.

Nothing here is used by a CONFIRM / FINAL run unless the parity test (PREREG_V2 / DEC-008: |dAP| <= 0.1 pp and
|df1_mean| <= 0.5 pp against the fp32 upstream path on an EXPLORE split) has passed and is cited.
"""

from __future__ import annotations

import types
from typing import Any

from roadobs.inference.uem_dd import UEMScores, check_window_geometry, upstream_windows


def _is_dinov2_attention(mod: Any) -> bool:
    return (type(mod).__name__ in ("Attention", "MemEffAttention") and hasattr(mod, "qkv") and hasattr(mod, "proj")
            and hasattr(mod, "num_heads") and hasattr(mod, "scale"))


def install_sdpa(model: Any) -> int:
    """Bind an SDPA forward on every DINOv2 attention instance of ``model``; returns the number patched."""
    import torch.nn.functional as F

    def _forward(self: Any, x: Any, attn_bias: Any = None) -> Any:
        if attn_bias is not None:
            raise AssertionError("nested-tensor attn_bias unsupported in the SDPA fast path")
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=self.scale)
        y = y.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(y))

    n = 0
    for mod in model.modules():
        if _is_dinov2_attention(mod):
            mod.forward = types.MethodType(_forward, mod)
            n += 1
    return n


def uninstall_sdpa(model: Any) -> int:
    """Drop the instance-level SDPA forwards (class forward = upstream naive attention again)."""
    n = 0
    for mod in model.modules():
        if _is_dinov2_attention(mod) and "forward" in vars(mod):
            del mod.forward
            n += 1
    return n


def score_batched(runner: Any, image_rgb: Any, window_batch: int) -> UEMScores:
    """Same contract and output checks as ``UEMDDRunner.score``, windows fed ``window_batch`` at a time."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    if window_batch < 1:
        raise ValueError(f"window_batch {window_batch} < 1")
    if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"expected HxWx3 uint8 RGB, got {image_rgb.dtype} {image_rgb.shape}")
    h, w = image_rgb.shape[:2]
    n_expected = check_window_geometry(h, w, runner.window, runner.stride)
    wins = upstream_windows(h, w, runner.window, runner.stride)
    wh, ww = runner.window
    model = runner.model
    n_ood = int(model.hparams.MODEL.OOD_HEAD.NUM_CLASSES)

    with torch.inference_mode():
        x = runner.transform(image=image_rgb)["image"].unsqueeze(0).to(runner.device)
        sem = torch.zeros((1, runner.num_classes, h, w), device=x.device).float()
        ood_acc = torch.zeros((1, n_ood, h, w), device=x.device).float()
        counter = torch.zeros((1, h, w), device=x.device).float()
        n_win = 0
        for c0 in range(0, len(wins), window_batch):
            chunk = wins[c0:c0 + window_batch]
            xb = torch.cat([x[:, :, i:ie, j:je] for i, ie, j, je in chunk], dim=0)
            out = model(xb, return_seg=True, return_ood=True)
            seg_up = F.interpolate(out.sem_seg, size=(wh, ww), mode="bilinear", align_corners=False)
            ood_up = F.interpolate(out.ood_score, size=(wh, ww), mode="bilinear", align_corners=False)
            for b, (i, ie, j, je) in enumerate(chunk):
                sem[:, :, i:ie, j:je] += seg_up[b:b + 1].float()
                ood_acc[:, :, i:ie, j:je] += ood_up[b:b + 1].float()
                counter[:, i:ie, j:je] += 1
            n_win += len(chunk)
            del out, seg_up, ood_up, xb
        sem /= counter.unsqueeze(1)
        ood_acc /= counter.unsqueeze(1)
        ood = ood_acc[:, 1]
        idd_under_ood = ood_acc[:, 0]
        idd, sem_argmax = sem.max(dim=1)
        llr = ood - idd - idd_under_ood
        sem_argmax_u8 = sem_argmax[0].to(torch.uint8)
        del sem, ood_acc, counter, x, sem_argmax

    if n_win != n_expected:
        raise RuntimeError(f"{n_win} windows fed != {n_expected} upstream windows")
    maps = {"llr": llr[0], "ood": ood[0], "idd_max_logit": idd[0], "idd_under_ood": idd_under_ood[0]}
    for k, v in maps.items():
        if tuple(v.shape) != (h, w) or v.dtype != torch.float32:
            raise RuntimeError(f"{k}: shape {tuple(v.shape)} dtype {v.dtype}, expected ({h}, {w}) float32")
        if not bool(torch.isfinite(v).all()):
            raise FloatingPointError(f"{k}: non-finite values in the score map")
    if tuple(sem_argmax_u8.shape) != (h, w) or sem_argmax_u8.dtype != torch.uint8:
        raise RuntimeError(f"sem_argmax: shape {tuple(sem_argmax_u8.shape)} dtype {sem_argmax_u8.dtype}")
    return UEMScores(n_windows=n_win, sem_argmax=sem_argmax_u8, **maps)


def _self_test() -> int:
    """CPU-only: a toy per-sample model with the upstream ``sliding_window_inference`` re-typed verbatim; batched
    k in {1, 2, 4, all} must match it (bit-exact for k=1); SDPA swap must match naive attention to 1e-5."""
    import json

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from easydict import EasyDict as edict

    torch.manual_seed(0)

    class Attention(nn.Module):  # verbatim DINOv2 naive attention
        def __init__(self, dim: int = 16, num_heads: int = 4) -> None:
            super().__init__()
            self.num_heads, self.scale = num_heads, (dim // num_heads) ** -0.5
            self.qkv, self.proj, self.proj_drop = nn.Linear(dim, dim * 3), nn.Linear(dim, dim), nn.Dropout(0.0)

        def forward(self, x: Any) -> Any:
            B, N, C = x.shape
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
            a = (q @ k.transpose(-2, -1)).softmax(dim=-1)
            return self.proj_drop(self.proj((a @ v).transpose(1, 2).reshape(B, N, C)))

    class Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hparams = edict(MODEL=edict(OOD_HEAD=edict(NUM_CLASSES=2)))
            self.embed, self.attn = nn.Conv2d(3, 16, 4, 4), Attention()
            self.seg, self.oodh = nn.Linear(16, 5), nn.Linear(16, 2)

        def forward(self, x: Any, return_seg: bool = True, return_ood: bool = True) -> Any:
            f = self.embed(x)
            B, C, H, W = f.shape
            t = self.attn(f.flatten(2).transpose(1, 2))
            m = t.transpose(1, 2).reshape(B, C, H, W).permute(0, 2, 3, 1)
            return edict(sem_seg=self.seg(m).permute(0, 3, 1, 2), ood_score=self.oodh(m).permute(0, 3, 1, 2))

        def sliding_window_inference(self, x: Any, y_shape: Any, num_classes: int, window_size: Any, stride: Any) -> Any:
            B, H, W = y_shape  # upstream ood_segmentation.py:465-545, re-typed
            out = edict(sem_seg=torch.zeros((B, num_classes, H, W)).float(), ood_score=torch.zeros((B, 2, H, W)).float())
            (wh, ww), (sh, sw) = window_size, stride
            hl, wl = list(zip(range(0, H - wh, sh), range(wh, H, sh))), list(zip(range(0, W - ww, sw), range(ww, W, sw)))
            if (H - wh) % sh != 0:
                hl.append((H - wh, H))
            if (W - ww) % sw != 0:
                wl.append((W - ww, W))
            cnt = torch.zeros(y_shape).float()
            for i, ie in hl:
                for j, je in wl:
                    o = self(x[:, :, i:ie, j:je])
                    out.sem_seg[:, :, i:ie, j:je] += F.interpolate(o.sem_seg, size=(wh, ww), mode="bilinear", align_corners=False)
                    out.ood_score[:, :, i:ie, j:je] += F.interpolate(o.ood_score, size=(wh, ww), mode="bilinear", align_corners=False)
                    cnt[:, i:ie, j:je] += 1
            out.sem_seg /= cnt.unsqueeze(1)
            out.ood_score /= cnt.unsqueeze(1)
            return out

    model = Toy().eval()
    img = (np.random.default_rng(0).random((52, 76, 3)) * 255).astype(np.uint8)
    runner = types.SimpleNamespace(
        model=model, device=torch.device("cpu"), window=(24, 32), stride=(12, 20), num_classes=5,
        transform=lambda image: {"image": torch.from_numpy(image).permute(2, 0, 1).float() / 255.0})
    with torch.inference_mode():
        x = runner.transform(image=img)["image"].unsqueeze(0)
        ref = model.sliding_window_inference(x, (1, 52, 76), 5, runner.window, runner.stride)
        ref_llr = (ref.ood_score[:, 1] - ref.sem_seg.max(1)[0] - ref.ood_score[:, 0])[0]
    n_win = len(upstream_windows(52, 76, runner.window, runner.stride))
    checks: dict[str, Any] = {"n_windows": n_win}
    for k in (1, 2, 4, n_win):
        s = score_batched(runner, img, k)
        d = float((s.llr - ref_llr).abs().max())
        checks[f"k{k}_max_abs_dllr"] = d
        checks[f"k{k}_ok"] = (d == 0.0 if k == 1 else d < 1e-5) and s.n_windows == n_win
    s1 = score_batched(runner, img, 1)
    n_patched = install_sdpa(model)
    s_sdpa = score_batched(runner, img, 4)
    checks["sdpa_patched"] = n_patched == 1
    checks["sdpa_max_abs_dllr"] = float((s_sdpa.llr - s1.llr).abs().max())
    checks["sdpa_ok"] = checks["sdpa_max_abs_dllr"] < 1e-5
    checks["sdpa_uninstalled"] = uninstall_sdpa(model) == 1 and bool(torch.equal(score_batched(runner, img, 1).llr, s1.llr))
    try:
        score_batched(runner, img, 0)
        checks["refuses_k0"] = False
    except ValueError:
        checks["refuses_k0"] = True
    ok = all(v for kk, v in checks.items()
             if kk.endswith("_ok") or kk in ("sdpa_patched", "sdpa_uninstalled", "refuses_k0"))
    print(json.dumps({"uem_fast_self_test": "PASS" if ok else "FAIL", **checks}))
    return 0 if ok else 1


if __name__ == "__main__":
    import sys

    raise SystemExit(_self_test() if "--self-test" in sys.argv else 2)
