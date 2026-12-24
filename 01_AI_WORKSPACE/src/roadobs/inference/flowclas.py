"""FlowCLAS (WACV 2026) guarded offline inference runner — zero modifications to ``third_party/FlowCLAS/``.

Run inside ``.venv-flowclas`` (minimal pure-Python deps: FrEIA, normflows, mmengine, SAM-2 with SAM2_BUILD_CUDA=0,
hydra-core; no mmcv / detectron2 / xformers / anomalib / cuml needed).

Faithful to ``third_party/FlowCLAS`` @ ``e1b0061`` (``src/configs/flowclas/flowclas_city.yaml``):
- Backbone: ``ReinsDinoV2(model='l', ckpt=rein_dinov2l_city.pth)`` over ``dinov2_vitl14_pretrain.pth``
  (uses our pinned offline DINOv2 hub tree ``checkpoints/torch_hub/hub/facebookresearch_dinov2_main`` @ ``85a24602``).
- Flow: FrEIA ``SequenceINN`` with 16 steps (ActNorm + PermuteRandom + AffineCouplingOneSided(ResidualSubnet))
  + ``MultivariateNormal(1024)`` base distribution + LayerNorm + optional ``seg_heads[0]`` (20 Cityscapes classes).
- Preprocessing (``FusedTransforms``): symmetric zero-pad (``border_mode=BORDER_CONSTANT, value=0.0``) to multiples
  of 14 in uint8, then ``/255.0`` and ImageNet normalize; upsample likelihood map to padded size, then symmetric
  ``crop_padding`` back to native ``(H, W)``.
- Exposes in ONE forward pass:
  * ``score_raw``: official ``AnomalyLikelihoodMap`` = ``1 - Bilinear(exp(mean_d log p))`` in ``[0, 1]`` (``F-raw``)
  * ``neg_log_p``: ``-Bilinear(mean_d log p)`` (unbounded, strictly monotonic with ``score_raw`` for L=1)
  * ``sem_argmax``: optional ``seg_heads[0](z)`` argmax upsampled & cropped to ``(H, W)`` uint8 (road = class 0)
  * ``score_sam``: optional official SAM 2.1 Hiera-L 20-bin histogram mode smoothing (``F-official``)

Safety / provenance guards (mirroring ``uem_dd.py``):
- ``sys.dont_write_bytecode = True`` (never dirties ``third_party/FlowCLAS`` or DINOv2 hub)
- SHA-256 verification of all 4 checkpoints in ``checkpoints/flowclas/`` + DINOv2 tree digest verification
- ``offline.install_network_guard()`` installed before model loading
- Surgical ``sys.modules`` package stubs bypass ``core/__init__.py``, ``engine.py`` (no TF32 mutation), and ``eva_02.py``
- Explicit SDPA memory-efficient attention guard (prevents 7.4 GiB ``math`` attention fallback on 1092x1932)
"""

from __future__ import annotations

import hashlib
import importlib
import math
import os
import subprocess
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np

sys.dont_write_bytecode = True

WORKSPACE_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
FLOWCLAS_DIR: Final[Path] = WORKSPACE_ROOT / "third_party" / "FlowCLAS"
FLOWCLAS_SRC: Final[Path] = FLOWCLAS_DIR / "src"
CKPT_DIR: Final[Path] = WORKSPACE_ROOT / "checkpoints" / "flowclas"
TORCH_HOME: Final[Path] = WORKSPACE_ROOT / "checkpoints" / "torch_hub"
HUB_DIR: Final[Path] = TORCH_HOME / "hub"
DINO_REPO_DIR: Final[Path] = HUB_DIR / "facebookresearch_dinov2_main"

FLOWCLAS_COMMIT: Final[str] = "e1b0061"
DINO_TREE_DIGEST: Final[str] = "8d3edb8a47c96b0d18095b730b731f708f940ae2b985f51884e0e4d6a33a0c9d"
DINO_TREE_NFILES: Final[int] = 162

CKPT_SHA256: Final[dict[str, str]] = {
    "best_cityscapes.ckpt": "a5e9f47d064183d2f14a50f95f1cf4ae8ca0a2c1a999365f13c4bd5e545c4000",
    "rein_dinov2l_city.pth": "64f4d765d2e145785cd26a0f99b0937407164e67c9f68b9a13b9e6fdd04f01a2",
    "dinov2_vitl14_pretrain.pth": "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428",
    "sam2.1_hiera_large.pt": "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318",
}

IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)
DIVISOR: Final[int] = 14


class FlowCLASLoadError(RuntimeError):
    """Raised when a FlowCLAS provenance, weight, or runtime guard fails."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _git_head(repo: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False).stdout.strip()


def _git_blob_tree_digest(root: Path) -> tuple[int, str, list[str]]:
    lines: list[str] = []
    pycache: list[str] = []
    for dp, dn, fn in os.walk(root):
        if "__pycache__" in dn:
            pycache.append(os.path.relpath(os.path.join(dp, "__pycache__"), root))
        dn[:] = sorted(d for d in dn if d != "__pycache__")
        for f in sorted(fn):
            p = os.path.join(dp, f)
            with open(p, "rb") as fh:
                b = fh.read()
            blob = hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
            lines.append(f"{os.path.relpath(p, root)}\t{blob}\n")
    lines.sort()
    return len(lines), hashlib.sha256("".join(lines).encode()).hexdigest(), pycache


def _install_flowclas_pkg_stubs() -> None:
    """Register lightweight package placeholders so upstream submodules load without triggering core/__init__.py."""
    if str(DINO_REPO_DIR) not in sys.path:
        sys.path.insert(0, str(DINO_REPO_DIR))

    def _stub_pkg(name: str, rel_dir: str) -> types.ModuleType:
        if name in sys.modules:
            return sys.modules[name]
        mod = types.ModuleType(name)
        mod.__path__ = [str(FLOWCLAS_SRC / rel_dir)]  # type: ignore[attr-defined]
        mod.__package__ = name
        sys.modules[name] = mod
        return mod

    _stub_pkg("core", "core")
    _stub_pkg("core.data", "core/data")
    _stub_pkg("core.data.base", "core/data/base")
    _stub_pkg("core.models", "core/models")
    _stub_pkg("core.models.flowclas", "core/models/flowclas")
    _stub_pkg("core.models.components", "core/models/components")
    _stub_pkg("core.models.components.feature_extractors", "core/models/components/feature_extractors")
    _stub_pkg("core.models.components.feature_extractors.rein", "core/models/components/feature_extractors/rein")
    _stub_pkg("core.models.components.flow", "core/models/components/flow")
    _stub_pkg("core.models.components.anomaly", "core/models/components/anomaly")
    _stub_pkg("core.models.components.utils", "core/models/components/utils")
    _stub_pkg("core.models.components.utils.sam2", "core/models/components/utils/sam2")

    # Provide minimal feature_extractors.build_feature_extractor routing ONLY to ReinsDinoV2 (avoids eva_02 / mmcv / xformers)
    reins_mod = importlib.import_module("core.models.components.feature_extractors.rein.reins_dinov2")
    fe_pkg = sys.modules["core.models.components.feature_extractors"]

    def _build_fe(backbone_name: str, backbone_cfg: dict | None = None, ckpt: str | None = None,
                  pretrained: bool = True, layers: list[int] | None = None):
        del backbone_cfg, pretrained, layers
        if backbone_name.lower() != "rein_dinov2":
            raise FlowCLASLoadError(f"unsupported backbone in surgical loader: {backbone_name!r}")
        enc = reins_mod.ReinsDinoV2(model="l", ckpt=ckpt)
        return enc, [enc.embed_dim], [enc.patch_size]

    fe_pkg.build_feature_extractor = _build_fe  # type: ignore[attr-defined]

    # Populate flow package exports expected by flowclas_model.py
    inv_mod = importlib.import_module("core.models.components.flow.invertible_modules")
    act_mod = importlib.import_module("core.models.components.flow.actnorm")
    sub_mod = importlib.import_module("core.models.components.flow.subnet")
    flow_pkg = sys.modules["core.models.components.flow"]
    flow_pkg.ActNorm = inv_mod.ActNorm  # type: ignore[attr-defined]
    flow_pkg.ActNormV2 = act_mod.ActNorm  # type: ignore[attr-defined]
    flow_pkg.build_subnet = sub_mod.build_subnet  # type: ignore[attr-defined]


def _load_best_cityscapes_state_dict(ckpt_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load ``best_cityscapes.ckpt`` cleanly without importing anomalib/FusedTransforms (only reads state_dict + meta)."""
    import pickle
    import torch

    class _DummyObj:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __setstate__(self, state: Any) -> None:
            self.__dict__["_state"] = state

    class _SafeUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module.startswith("core.data.base.transforms") or module.startswith("albumentations"):
                return _DummyObj
            return super().find_class(module, name)

    class _DummyPickleModule:
        Unpickler = _SafeUnpickler
        load = staticmethod(lambda f, **kw: _SafeUnpickler(f, **kw).load())
        UnpicklingError = pickle.UnpicklingError

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False, pickle_module=_DummyPickleModule)
    sd_raw = raw["state_dict"]
    sd = {k[len("model."):]: v for k, v in sd_raw.items() if k.startswith("model.")}
    meta = {"epoch": raw.get("epoch"), "global_step": raw.get("global_step"), "n_raw_keys": len(sd_raw), "n_model_keys": len(sd)}
    return sd, meta


def pad_to_divisor(image_rgb: np.ndarray, divisor: int = DIVISOR) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Exact match to ``FusedTransforms``: ``A.PadIfNeeded(divisor=14, border_mode=BORDER_CONSTANT, value=0)``."""
    import cv2

    h, w = image_rgb.shape[:2]
    pad_h = (divisor - (h % divisor)) % divisor
    pad_w = (divisor - (w % divisor)) % divisor
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    if pad_h == 0 and pad_w == 0:
        return image_rgb, (0, 0, 0, 0)
    padded = cv2.copyMakeBorder(image_rgb, top, bottom, left, right, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return padded, (top, bottom, left, right)


def crop_from_padding(t: Any, ori_hw: tuple[int, int], pads: tuple[int, int, int, int]) -> Any:
    top, _, left, _ = pads
    h, w = ori_hw
    return t[..., top:top + h, left:left + w]


def preprocess_flowclas(image_rgb: np.ndarray, device: Any) -> tuple[Any, tuple[int, int, int, int]]:
    """Exact ``FusedTransforms`` eval preprocessing: uint8 pad(0) -> float32/255 -> ImageNet norm."""
    import torch

    if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"expected HxWx3 uint8 RGB, got {image_rgb.dtype} {image_rgb.shape}")
    padded, pads = pad_to_divisor(image_rgb, DIVISOR)
    x = torch.from_numpy(np.ascontiguousarray(padded)).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
    x.div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    x.sub_(mean).div_(std)
    return x, pads


def preprocess_sam2(image_rgb: np.ndarray, device: Any) -> Any:
    """Exact upstream ``cityscapes_coco.py:247`` SAM 2.1 input: ``A.Resize(1024, 1024)`` -> /255 -> ImageNet norm."""
    import cv2
    import torch

    resized = cv2.resize(image_rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(np.ascontiguousarray(resized)).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
    x.div_(255.0)
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    x.sub_(mean).div_(std)
    return x


def sam2_histogram_mode_smooth(score_map_hw: Any, mask_list: list[dict[str, Any]], *, num_bins: int = 20) -> Any:
    """Exact upstream ``FlowCLAS.post_process_w_sam_masks`` (``flowclas_module.py:344-359``).

    Keeps native ``np.float32`` scalars in ``np.linspace(scores.min(), scores.max(), num_bins + 1)`` and
    ``edges[mode_idx]`` (audit #60 obs. 1: promoting to Python ``float64`` shifts NumPy 2.x bin edges by 1 ULP on
    float32 boundary values and can flip mode bin selection).
    """
    import torch

    out = score_map_hw.clone()
    for instance in mask_list:
        mask = torch.from_numpy(instance["segmentation"]).to(device=out.device, dtype=torch.bool)
        if not bool(mask.any()):
            continue
        scores = out[mask].detach().cpu().numpy()
        smin, smax = scores.min(), scores.max()
        bins = np.linspace(smin, smax, num_bins + 1)
        hist, edges = np.histogram(scores, bins=bins)
        mode_idx = int(np.argmax(hist))
        mode_min, mode_max = edges[mode_idx], edges[mode_idx + 1]
        mode_scores = scores[(scores >= mode_min) & (scores < mode_max)]
        if len(mode_scores) > 0:
            fill = torch.tensor(mode_scores.mean(), device=out.device, dtype=out.dtype)
            out[mask & ((out < mode_min) | (out > mode_max))] = fill
    return out


@dataclass(frozen=True)
class FlowCLASScores:
    score_raw: Any          # (H, W) float32 on device, [0, 1], official AnomalyLikelihoodMap
    neg_log_p: Any          # (H, W) float32 on device, -Bilinear(log_p) (unbounded monotonic)
    score_sam: Any = None   # optional (H, W) float32 after SAM 2.1 official mode smoothing
    sem_argmax: Any = None  # optional (H, W) uint8 from seg_heads[0](z) (Cityscapes road = 0)
    n_sam_masks: int = 0
    padded_hw: tuple[int, int] = (0, 0)


@dataclass
class FlowCLASRunner:
    model: Any
    anomaly_map: Any
    device: Any
    mask_generator: Any = None
    provenance: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        device: str = "cuda",
        *,
        use_sam: bool = False,
        sam_points_per_side: int = 32,
        sam_points_per_batch: int = 64,
        apply_budget: bool = True,
    ) -> FlowCLASRunner:
        t0 = time.time()
        os.environ["TORCH_HOME"] = str(TORCH_HOME)
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

        from roadobs.offline import blocked_attempts, install_network_guard

        prov: dict[str, Any] = {
            "flowclas_dir": str(FLOWCLAS_DIR),
            "flowclas_commit": _git_head(FLOWCLAS_DIR),
            "use_sam": use_sam,
            "sam_points_per_side": sam_points_per_side if use_sam else None,
            "sam_points_per_batch": sam_points_per_batch if use_sam else None,
            "sam2_build_cuda": 0,
        }
        if not prov["flowclas_commit"].startswith(FLOWCLAS_COMMIT):
            raise FlowCLASLoadError(f"FlowCLAS commit {prov['flowclas_commit']} != pinned {FLOWCLAS_COMMIT}")

        n_dino, dig_dino, pyc_dino = _git_blob_tree_digest(DINO_REPO_DIR)
        prov["dinov2_tree_pre"] = {"n_files": n_dino, "digest": dig_dino, "pycache": pyc_dino}
        if (n_dino, dig_dino, pyc_dino) != (DINO_TREE_NFILES, DINO_TREE_DIGEST, []):
            raise FlowCLASLoadError(f"DINOv2 hub tree mismatch: {prov['dinov2_tree_pre']}")

        # Verify SHA-256 of all required checkpoints BEFORE loading any weights
        req_ckpts = ["best_cityscapes.ckpt", "rein_dinov2l_city.pth", "dinov2_vitl14_pretrain.pth"]
        if use_sam:
            req_ckpts.append("sam2.1_hiera_large.pt")
        prov["assets"] = {}
        for name in req_ckpts:
            p = CKPT_DIR / name
            if not p.exists():
                raise FlowCLASLoadError(f"missing checkpoint: {p}")
            got = _sha256_file(p)
            if got != CKPT_SHA256[name]:
                raise FlowCLASLoadError(f"SHA-256 mismatch for {name}: got {got} != {CKPT_SHA256[name]}")
            prov["assets"][name] = {"sha256": got, "size": p.stat().st_size}

        install_network_guard()
        import torch

        _install_flowclas_pkg_stubs()
        reins_mod = importlib.import_module("core.models.components.feature_extractors.rein.reins_dinov2")
        fm_mod = importlib.import_module("core.models.flowclas.flowclas_model")
        am_mod = importlib.import_module("core.models.components.anomaly.anomaly_map_ll")

        # Redirect upstream relative "../misc/hub/checkpoints/dinov2_vitl14_pretrain.pth" strictly to verified local file
        orig_load_ckpt = reins_mod._load_checkpoint
        vitl_path = str(CKPT_DIR / "dinov2_vitl14_pretrain.pth")
        reins_path = str(CKPT_DIR / "rein_dinov2l_city.pth")

        def _redirect_load(filename: str, logger: Any = None, map_location: str = "cpu") -> Any:
            if "dinov2_vitl14_pretrain.pth" in str(filename):
                return orig_load_ckpt(vitl_path, logger=logger, map_location=map_location)
            return orig_load_ckpt(filename, logger=logger, map_location=map_location)

        reins_mod._load_checkpoint = _redirect_load
        try:
            model = fm_mod.FlowCLASModel(
                backbone="rein_dinov2",
                backbone_cfg={},
                proj_dim=128,
                num_classes=20,
                backbone_ckpt=reins_path,
                pretrained=True,
                flow_steps=16,
                subnet_type="residual",
                flow_type="simple",
                use_seg=True,
                layers=[0, 1, 2, 3],
            )
        finally:
            reins_mod._load_checkpoint = orig_load_ckpt

        sd, ckpt_meta = _load_best_cityscapes_state_dict(CKPT_DIR / "best_cityscapes.ckpt")
        prov["best_cityscapes_meta"] = ckpt_meta
        # FlowCLASModel.state_dict() excludes feature_extractor (frozen backbone loaded above).
        # base_dists.0.log_normalizer is a deterministic constant buffer (-0.5*D*log(2*pi)) computed in __init__
        # (distributions.py:15) and omitted from older checkpoint saves; verify its exact analytical value below.
        missing, unexpected = model.load_state_dict(sd, strict=False)
        non_fe_missing = [
            k for k in missing
            if not k.startswith("feature_extractor.") and k != "base_dists.0.log_normalizer"
        ]
        if non_fe_missing or unexpected:
            raise FlowCLASLoadError(f"FlowCLAS state_dict mismatch: missing={non_fe_missing[:5]}, unexpected={unexpected[:5]}")
        expected_ln = torch.tensor(-0.5 * 1024 * math.log(2.0 * math.pi), dtype=model.base_dists[0].log_normalizer.dtype)
        if not bool(torch.allclose(model.base_dists[0].log_normalizer, expected_ln, rtol=1e-6, atol=1e-6)):
            raise FlowCLASLoadError("base_dists.0.log_normalizer does not match analytical Gaussian constant")
        # Verify loaded flow/norm/head tensors match checkpoint bit-exactly
        msd = model.state_dict()
        bad = [k for k in sd if k not in msd or not torch.equal(msd[k], sd[k])]
        if bad:
            raise FlowCLASLoadError(f"FlowCLAS tensor equality failed on {len(bad)} keys (e.g. {bad[:5]})")
        prov["state_dict_eq_ckpt"] = True
        model.eval()
        anomaly_map = am_mod.AnomalyLikelihoodMap(use_gaussian=False)

        dev = torch.device(device)
        prov["float32_matmul_precision"] = torch.get_float32_matmul_precision()
        prov["cuda_matmul_allow_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
        prov["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
        if prov["float32_matmul_precision"] != "highest" or prov["cuda_matmul_allow_tf32"]:
            raise FlowCLASLoadError("float32 matmul precision differs from clean FP32 defaults")

        prov["vram_fraction"] = None
        if dev.type == "cuda" and apply_budget:
            from roadobs.profiling import apply_vram_budget

            prov["vram_fraction"] = apply_vram_budget(dev)

        model.to(dev)
        if any(m.training for m in model.modules()):
            raise FlowCLASLoadError("FlowCLAS submodule still in train mode")

        mask_gen = None
        if use_sam:
            from sam2.build_sam import build_sam2

            amg_mod = importlib.import_module("core.models.components.utils.sam2.automatic_mask_generator")
            sam2_model = build_sam2(
                "configs/sam2.1/sam2.1_hiera_l.yaml",
                str(CKPT_DIR / "sam2.1_hiera_large.pt"),
                device=dev,
            )
            sam2_model.eval()
            mask_gen = amg_mod.SAM2AutomaticMaskGenerator(
                sam2_model,
                points_per_side=sam_points_per_side,
                points_per_batch=sam_points_per_batch,
            )

        n_post, dig_post, pyc_post = _git_blob_tree_digest(DINO_REPO_DIR)
        if (n_post, dig_post, pyc_post) != (DINO_TREE_NFILES, DINO_TREE_DIGEST, []):
            raise FlowCLASLoadError("DINOv2 hub tree mutated during FlowCLAS load")
        prov["network_attempts_blocked"] = blocked_attempts()
        prov["torch"] = torch.__version__
        prov["device"] = str(dev)
        prov["n_params_total"] = sum(p.numel() for p in model.parameters())
        prov["load_total_s"] = round(time.time() - t0, 2)
        if dev.type == "cuda":
            prov["gpu_name"] = torch.cuda.get_device_name(dev)

        return cls(model=model, anomaly_map=anomaly_map, device=dev, mask_generator=mask_gen, provenance=prov)

    def score(
        self,
        image_rgb: np.ndarray,
        *,
        run_sam: bool = False,
        return_sem_argmax: bool = True,
        timing: dict[str, float] | None = None,
    ) -> FlowCLASScores:
        """``timing`` (optional, audit #57 obs. 4): filled with ``raw_end`` (perf_counter after a CUDA sync at the end
        of the F-raw stage, i.e. before SAM) and ``raw_peak_alloc`` (bytes) so F-raw latency / VRAM are separable."""
        import torch
        import torch.nn.functional as F
        from torch.nn.attention import SDPBackend, sdpa_kernel

        h, w = image_rgb.shape[:2]
        x, pads = preprocess_flowclas(image_rgb, self.device)
        ph, pw = int(x.shape[-2]), int(x.shape[-1])

        backends = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION]
        if self.device.type != "cuda":
            backends = [SDPBackend.MATH]

        with torch.inference_mode(), sdpa_kernel(backends):
            out = self.model(x)
            # Check raw log_p finiteness BEFORE upstream nan_to_num (audit E1 guard)
            lp0 = out["log_p"][0]
            if not bool(torch.isfinite(lp0).all()):
                raise FloatingPointError("FlowCLAS log_p contains non-finite values before nan_to_num")

            # Official F-raw: AnomalyLikelihoodMap (1 - upsample(exp(log_p)))
            amap_pad = self.anomaly_map(out, shape=(ph, pw))
            score_raw = crop_from_padding(amap_pad, (h, w), pads)[0, 0].contiguous()

            # Unbounded monotonic score: -Bilinear(log_p)
            nlp_pad = -F.interpolate(lp0, size=(ph, pw), mode="bilinear", align_corners=False)
            neg_log_p = crop_from_padding(nlp_pad, (h, w), pads)[0, 0].contiguous()

            sem_argmax = None
            if return_sem_argmax and self.model.seg_heads is not None:
                seg_logits = self.model.seg_heads[0](out["z"][0])
                seg_up = F.interpolate(seg_logits, size=(ph, pw), mode="bilinear", align_corners=False)
                sem_argmax = crop_from_padding(seg_up, (h, w), pads).argmax(dim=1)[0].to(torch.uint8).contiguous()

            del out, x, lp0, amap_pad, nlp_pad
            if timing is not None:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                    timing["raw_peak_alloc"] = float(torch.cuda.max_memory_allocated(self.device))
                timing["raw_end"] = time.perf_counter()

            score_sam = None
            n_sam = 0
            if run_sam:
                if self.mask_generator is None:
                    raise RuntimeError("run_sam=True requested but runner loaded with use_sam=False")
                sam_x = preprocess_sam2(image_rgb, self.device)
                mask_list = self.mask_generator.generate(sam_x, [h, w])[0]
                n_sam = len(mask_list)
                score_sam = sam2_histogram_mode_smooth(score_raw, mask_list, num_bins=20)
                del sam_x, mask_list

        for name, t in (("score_raw", score_raw), ("neg_log_p", neg_log_p)):
            if tuple(t.shape) != (h, w) or t.dtype != torch.float32 or not bool(torch.isfinite(t).all()):
                raise FloatingPointError(f"FlowCLAS {name} invalid: shape={tuple(t.shape)} dtype={t.dtype}")
        if score_sam is not None and (tuple(score_sam.shape) != (h, w) or not bool(torch.isfinite(score_sam).all())):
            raise FloatingPointError("FlowCLAS score_sam invalid")

        return FlowCLASScores(
            score_raw=score_raw,
            neg_log_p=neg_log_p,
            score_sam=score_sam,
            sem_argmax=sem_argmax,
            n_sam_masks=n_sam,
            padded_hw=(ph, pw),
        )


def _cpu_self_test() -> int:
    import json

    checks: list[tuple[str, bool]] = []

    def chk(name: str, cond: bool) -> None:
        checks.append((name, bool(cond)))
        if not cond:
            raise AssertionError(f"FlowCLAS self-test failed: {name}")

    for hw in ((720, 1280), (1024, 2048), (1080, 1920), (513, 1025)):
        img = np.zeros((*hw, 3), dtype=np.uint8)
        pad, pads = pad_to_divisor(img, 14)
        chk(f"pad_div14_{hw}", pad.shape[0] % 14 == 0 and pad.shape[1] % 14 == 0)
        import torch

        t = torch.arange(pad.shape[0] * pad.shape[1], dtype=torch.float32).view(1, 1, pad.shape[0], pad.shape[1])
        c = crop_from_padding(t, hw, pads)
        chk(f"crop_shape_{hw}", tuple(c.shape[-2:]) == hw)

    # Test SAM mode smoother determinism and exact behavior on synthetic mask (continuous scores inside mode bin)
    import torch

    s = torch.zeros((16, 16), dtype=torch.float32)
    s[2:10, 2:10] = 0.78
    s[9, 9] = 0.90  # upper tail so mode bin is strictly below smax
    s[2, 2] = 0.05  # lower outlier inside mask
    m = np.zeros((16, 16), dtype=bool)
    m[2:10, 2:10] = True
    sm = sam2_histogram_mode_smooth(s, [{"segmentation": m}], num_bins=20)
    chk("sam_smooth_outlier_fixed", abs(float(sm[2, 2]) - 0.78) < 1e-4 and abs(float(sm[9, 9]) - 0.78) < 1e-4 and float(sm[0, 0]) == 0.0)

    # Audit #60 obs. 1: bit-exact parity with upstream flowclas_module.py:345-359 across 200 float32 boundary trials
    rng = np.random.default_rng(42)
    grid = np.round(np.arange(0, 21) * 0.05, 2).astype(np.float32)
    n_diff = 0
    for _ in range(200):
        vals = rng.choice(grid, size=7)
        ts = torch.from_numpy(vals.reshape(1, 7))
        mk_arr = np.ones((1, 7), dtype=bool)
        amap = ts.clone().view(1, 1, 1, 7)
        mk_t = torch.from_numpy(mk_arr)[None, ...]
        sc = amap[0][mk_t.bool()].cpu().numpy()
        bn = np.linspace(sc.min(), sc.max(), 21)
        hs, ed = np.histogram(sc, bins=bn)
        mi = np.argmax(hs)
        mmin, mmax = ed[mi], ed[mi + 1]
        mbs = sc[(sc >= mmin) & (sc < mmax)]
        if len(mbs) > 0:
            amap[0, mk_t & ((amap[0] < mmin) | (amap[0] > mmax))] = torch.tensor(mbs.mean(), device=amap.device)
        got = sam2_histogram_mode_smooth(ts, [{"segmentation": mk_arr}], num_bins=20)
        if not torch.equal(amap[0, 0], got):
            n_diff += 1
    chk("sam_smooth_upstream_bit_exact_200", n_diff == 0)

    # Verify offline CPU load (no GPU) of FlowCLASModel + SAM 2.1 Hiera-L + all 4 checkpoints!
    runner = FlowCLASRunner.load(device="cpu", use_sam=True, apply_budget=False)
    chk("cpu_load_ok", runner.provenance["state_dict_eq_ckpt"] is True and runner.provenance["network_attempts_blocked"] == [])
    chk("sam2_loaded_ok", runner.mask_generator is not None)

    print(json.dumps({"self_test": "PASS", "passed": len(checks), "total": len(checks),
                      "load_s": runner.provenance["load_total_s"],
                      "n_params": runner.provenance["n_params_total"],
                      "ckpt_meta": runner.provenance["best_cityscapes_meta"]}, indent=2))
    return 0


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        raise SystemExit(_cpu_self_test())
