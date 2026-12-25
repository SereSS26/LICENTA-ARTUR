"""V2-S2 P0: Tiny RGB Obstacle Detector (PREREG_V2 §2.4: ``0.2–0.8M`` params, stride ``2/4``).

RGB-only dense objectness for small road obstacles that UEM / FlowCLAS miss (Coverage@32 = 9/95, E03 DEV-synth
recall 0/362 on 50–256 px). Encoder: inverted-residual (MobileNetV2-style) blocks down to stride 16 with dilated
context; FPN-style top-down decoder to stride 4, refined at stride 2 with the stem features; one logit per pixel at
stride 2, bilinearly upsampled to the input size. Trained only on ``roadobs.train_paste`` TRAIN samples."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

PARAM_RANGE = (200_000, 800_000)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _cbr(cin: int, cout: int, k: int = 3, s: int = 1, d: int = 1, groups: int = 1, act: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Conv2d(cin, cout, k, s, padding=d * (k // 2), dilation=d, groups=groups, bias=False),
                               nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.ReLU6(inplace=True))
    return nn.Sequential(*layers)


class InvRes(nn.Module):
    def __init__(self, cin: int, cout: int, s: int = 1, d: int = 1, expand: int = 4) -> None:
        super().__init__()
        mid = cin * expand
        self.use_res = s == 1 and cin == cout
        self.body = nn.Sequential(_cbr(cin, mid, 1), _cbr(mid, mid, 3, s, d, groups=mid), _cbr(mid, cout, 1, act=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.body(x)
        return x + y if self.use_res else y


class TinyRGBDetector(nn.Module):
    def __init__(self, width: tuple[int, int, int, int] = (24, 40, 72, 112), dec: int = 48) -> None:
        super().__init__()
        c2, c4, c8, c16 = width
        self.stem = nn.Sequential(_cbr(3, c2, 3, 2), _cbr(c2, c2, 3, 1, groups=c2), _cbr(c2, c2, 1))      # /2
        self.s4 = nn.Sequential(InvRes(c2, c4, 2), InvRes(c4, c4), InvRes(c4, c4))                        # /4
        self.s8 = nn.Sequential(InvRes(c4, c8, 2), InvRes(c8, c8, d=2), InvRes(c8, c8, d=4))              # /8
        self.s16 = nn.Sequential(InvRes(c8, c16, 2), InvRes(c16, c16, d=2), InvRes(c16, c16, d=4))        # /16
        self.lat16, self.lat8, self.lat4 = _cbr(c16, dec, 1), _cbr(c8, dec, 1), _cbr(c4, dec, 1)
        self.fuse8 = _cbr(dec, dec, 3, groups=dec)
        self.fuse4 = nn.Sequential(_cbr(dec, dec, 3, groups=dec), _cbr(dec, dec, 1))
        self.lat2 = _cbr(c2, dec // 2, 1)
        self.ref2 = nn.Sequential(_cbr(dec + dec // 2, dec // 2, 3), _cbr(dec // 2, dec // 2, 3, groups=dec // 2))
        self.head = nn.Conv2d(dec // 2, 1, 1)
        nn.init.constant_(self.head.bias, -4.6)  # prior p ~ 1 % obstacle pixels (focal-loss style init)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, rgb_uint8: torch.Tensor) -> torch.Tensor:
        """``rgb_uint8``: (B, 3, H, W) in [0, 255] (any float/uint8 dtype) -> logits (B, 1, H, W)."""
        h, w = rgb_uint8.shape[-2:]
        x = (rgb_uint8.float() / 255.0 - self.mean) / self.std
        f2 = self.stem(x)
        f4 = self.s4(f2)
        f8 = self.s8(f4)
        f16 = self.s16(f8)
        p = self.lat16(f16)
        p = self.fuse8(self.lat8(f8) + F.interpolate(p, size=f8.shape[-2:], mode="bilinear", align_corners=False))
        p = self.fuse4(self.lat4(f4) + F.interpolate(p, size=f4.shape[-2:], mode="bilinear", align_corners=False))
        p = F.interpolate(p, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        r = self.ref2(torch.cat([p, self.lat2(f2)], dim=1))
        return F.interpolate(self.head(r), size=(h, w), mode="bilinear", align_corners=False)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def _self_test() -> int:
    import json

    torch.manual_seed(0)
    m = TinyRGBDetector().eval()
    n = n_params(m)
    c = {"param_range": PARAM_RANGE[0] <= n <= PARAM_RANGE[1]}
    x = torch.randint(0, 256, (1, 3, 256, 512), dtype=torch.uint8)
    with torch.no_grad():
        y = m(x)
    c["output_shape_full_res"] = tuple(y.shape) == (1, 1, 256, 512)
    c["finite"] = bool(torch.isfinite(y).all())
    c["prior_bias"] = abs(float(torch.sigmoid(y).mean()) - 0.01) < 0.01
    x2 = torch.randint(0, 256, (1, 3, 250, 502), dtype=torch.uint8)  # non-multiple of 16
    with torch.no_grad():
        c["odd_size_ok"] = tuple(m(x2).shape) == (1, 1, 250, 502)
    m.train()
    loss = F.binary_cross_entropy_with_logits(m(x.float()), torch.zeros(1, 1, 256, 512))
    loss.backward()
    c["grads_finite"] = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in m.parameters())
    good = all(c.values())
    print(json.dumps({"tiny_rgb_self_test": "PASS" if good else "FAIL", "n_params": n, **c}, indent=2))
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(_self_test())
