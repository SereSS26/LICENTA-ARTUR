"""UEM D-D baseline inference runner: the single code path for G0-07d / G1 (method variants plug in later).

Faithful to the upstream *test* path of ``third_party/UEM-likelihood-ratio`` @ ``1d76b9d``. Upstream code is
CALLED, never re-implemented:

* ``evaluate_ood.py``: ``OoDSegmentationModel.load_from_checkpoint(d_d.ckpt, segmentor_ckpt=linear-segmentor.ckpt)``,
  then ``Trainer(precision='32').test`` = ``model.eval()`` + inference mode + fp32 with torch's default TF32 flags
  (matmul ``highest``; cuDNN TF32 left at torch's default and recorded).
* ``RoadAnomaly.read_image``: ``cv2.imread`` BGR -> RGB uint8 at native resolution (no resize, no pad).
* ``SemanticSegmentationDataModule.get_transformations().road_anomaly`` = ``A.Normalize(ImageNet) + ToTensorV2``
  (the same transform upstream uses for Road Anomaly and Fishyscapes LaF).
* ``OoDSegmentationModel.test_step``: ``sliding_window_inference(window=SOLVER.EVAL_WINDOW_SIZE,
  stride=SOLVER.EVAL_STRIDE)``, then ``llr = ood[:, 1] - max_c sem_seg[:, c] - ood[:, 0]``.

Load-time guards (audit iter #4 §4):

* the hub dir is pinned to ``checkpoints/torch_hub/hub`` (never ``~/.cache/torch/hub``, which holds a newer,
  unpinned DINOv2). The DINOv2 code tree digest (git blob SHA-1 per file) must equal the pin before AND after
  model construction, with no ``__pycache__``;
* sha256 pin + strict allowlist unpickling (``ckpt_io.restricted_load``) of ``d_d.ckpt``, ``linear-segmentor.ckpt``
  and the DINOv2 pretrain ``.pth``, BEFORE Lightning / ``torch.hub`` fully unpickle them (both use
  ``weights_only=False``);
* after loading, ``model.state_dict()`` must equal the hash-verified ``d_d`` state_dict bit-exactly, with the same
  key set. So the weights in use ARE the verified bytes, even if a file changed between the check and the re-read;
* the in-process network guard (``offline.install_network_guard``) is on, and no module may come from
  ``~/.cache/torch/hub``.

Score maps live in memory only. AGENTS.md §1.3 forbids FP32 maps on disk during development.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np

sys.dont_write_bytecode = True  # importing UEM / the hub must not write __pycache__ into third_party/ or the hub

WORKSPACE_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
UEM_DIR: Final[Path] = WORKSPACE_ROOT / "third_party" / "UEM-likelihood-ratio"
CKPT_DIR: Final[Path] = WORKSPACE_ROOT / "checkpoints" / "d_d"
TORCH_HOME: Final[Path] = WORKSPACE_ROOT / "checkpoints" / "torch_hub"
HUB_DIR: Final[Path] = TORCH_HOME / "hub"
DINO_REPO_DIR: Final[Path] = HUB_DIR / "facebookresearch_dinov2_main"
DINO_PTH: Final[Path] = HUB_DIR / "checkpoints" / "dinov2_vitb14_reg4_pretrain.pth"
USER_HUB: Final[Path] = Path("~/.cache/torch/hub").expanduser()

# Pins verified in G0-07b (results/g0/d_d_ckpt_verify.json; coord/HANDOFF/2026-12-14-claude-iter4.md).
CKPT_SHA256: Final[dict[str, str]] = {
    "d_d.ckpt": "a50fb82f2207214b3aabb17cc828c2223d851fccbc649adaa49ce747ae04f76d",
    "linear-segmentor.ckpt": "5b2e5fe0019a4037a7ee240e4e05c06d1123064cb6a661c9a30dba642533a401",
    "dinov2_vitb14_reg4_pretrain.pth": "73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71",
}
UEM_COMMIT: Final[str] = "1d76b9d"
DINO_COMMIT: Final[str] = "85a24602099d397264d5b30461ad7f3bfd726ca1"
DINO_TREE_DIGEST: Final[str] = "8d3edb8a47c96b0d18095b730b731f708f940ae2b985f51884e0e4d6a33a0c9d"
DINO_TREE_NFILES: Final[int] = 162


class LoadGuardError(RuntimeError):
    """A load-time provenance guard failed; the model must not be used."""


# --------------------------------------------------------------------------------------
# helpers (pure, no torch)
# --------------------------------------------------------------------------------------
def git_blob_tree_digest(root: Path) -> tuple[int, str, list[str]]:
    """(n_files, sha256 of sorted ``"relpath\\tgit-blob-sha1\\n"`` lines, __pycache__ dirs found)."""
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


def upstream_windows(h: int, w: int, window: tuple[int, int], stride: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    """The exact window list of ``OoDSegmentationModel.sliding_window_inference`` (used as an independent cross-check
    of the number of forward calls and of full pixel coverage; inference itself calls the upstream method)."""
    wh, ww = window
    sh, sw = stride
    h_loop = list(zip(range(0, h - wh, sh), range(wh, h, sh)))
    w_loop = list(zip(range(0, w - ww, sw), range(ww, w, sw)))
    if (h - wh) % sh != 0:
        h_loop.append((h - wh, h))
    if (w - ww) % sw != 0:
        w_loop.append((w - ww, w))
    return [(i, i_end, j, j_end) for i, i_end in h_loop for j, j_end in w_loop]


def check_window_geometry(h: int, w: int, window: tuple[int, int], stride: tuple[int, int]) -> int:
    """Raise if upstream's loop would silently mis-handle this size; return the number of windows.

    Upstream slices with negative starts when ``h < window`` and leaves the last rows/cols uncovered
    (counter 0 -> 0/0 = NaN) when ``(h - wh) % sh == 0`` with ``h > wh``. Both are refused here.
    """
    wh, ww = window
    if h < wh or w < ww:
        raise ValueError(f"image {h}x{w} smaller than the sliding window {wh}x{ww}")
    wins = upstream_windows(h, w, window, stride)
    cov = np.zeros((h, w), dtype=np.int32)
    for i, i_end, j, j_end in wins:
        cov[i:i_end, j:j_end] += 1
    if not wins or int(cov.min()) < 1:
        raise ValueError(f"upstream sliding window leaves pixels uncovered for {h}x{w} (window {window}, stride {stride})")
    return len(wins)


def read_image_rgb(path: str | os.PathLike[str]) -> np.ndarray:
    """``RoadAnomaly.read_image``: cv2 BGR -> RGB, uint8, native resolution."""
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"cv2 could not read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _git_head(repo: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                          check=False).stdout.strip()


# --------------------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class UEMScores:
    """Per-image score maps on the model device, (H, W) float32, at the image's native resolution.

    ``llr`` is the UEM D-D anomaly score (higher = more anomalous). The other three are its components:
    ``llr = ood - idd_max_logit - idd_under_ood``.
    """

    llr: Any
    ood: Any
    idd_max_logit: Any
    idd_under_ood: Any
    n_windows: int
    sem_argmax: Any = None


@dataclass
class UEMDDRunner:
    model: Any
    transform: Any
    device: Any
    window: tuple[int, int]
    stride: tuple[int, int]
    num_classes: int
    ignore_index: int
    provenance: dict[str, Any] = field(default_factory=dict)
    _n_forward: int = 0

    # -- construction --------------------------------------------------------------------
    @classmethod
    def load(cls, device: str = "cuda", *, apply_budget: bool = True) -> UEMDDRunner:
        """Verify every asset, load the D-D model on CPU, check the weights, then move it to ``device``."""
        t0 = time.time()
        os.environ["TORCH_HOME"] = str(TORCH_HOME)
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

        from roadobs.ckpt_io import restricted_load
        from roadobs.offline import blocked_attempts, install_network_guard

        prov: dict[str, Any] = {"uem_dir": str(UEM_DIR), "torch_home": str(TORCH_HOME), "dinov2_commit": DINO_COMMIT}
        prov["uem_commit"] = _git_head(UEM_DIR)
        if not prov["uem_commit"].startswith(UEM_COMMIT):
            raise LoadGuardError(f"UEM checkout {prov['uem_commit']} != pinned {UEM_COMMIT}")

        n, dig, pyc = git_blob_tree_digest(DINO_REPO_DIR)
        prov["dinov2_tree_pre"] = {"n_files": n, "digest": dig, "pycache": pyc}
        if (n, dig, pyc) != (DINO_TREE_NFILES, DINO_TREE_DIGEST, []):
            raise LoadGuardError(f"DINOv2 hub tree mismatch before load: {prov['dinov2_tree_pre']}")

        # sha256 pin + strict allowlist unpickling BEFORE any full (weights_only=False) unpickle.
        ckpt_paths = {"d_d.ckpt": CKPT_DIR / "d_d.ckpt", "linear-segmentor.ckpt": CKPT_DIR / "linear-segmentor.ckpt",
                      "dinov2_vitb14_reg4_pretrain.pth": DINO_PTH}
        prov["assets"] = {}
        dd_state: dict[str, Any] | None = None
        for name, path in ckpt_paths.items():
            obj, rep = restricted_load(path, CKPT_SHA256[name], mode="strict")
            st = path.stat()
            prov["assets"][name] = {"sha256": rep["sha256"], "globals_seen": rep["globals_seen"],
                                    "mode_octal": oct(st.st_mode & 0o777), "size": st.st_size}
            if name == "d_d.ckpt":
                dd_state = obj["state_dict"]
                prov["assets"][name]["global_step"] = obj.get("global_step")
            del obj

        install_network_guard()
        import torch

        torch.hub.set_dir(str(HUB_DIR))
        if Path(torch.hub.get_dir()) != HUB_DIR:
            raise LoadGuardError(f"torch.hub dir {torch.hub.get_dir()} != {HUB_DIR}")
        if str(UEM_DIR) not in sys.path:
            sys.path.insert(0, str(UEM_DIR))
        from datamodules.semantic_segmentation import SemanticSegmentationDataModule
        from modeling.ood_segmentation import OoDSegmentationModel

        tl = time.time()
        model = OoDSegmentationModel.load_from_checkpoint(
            str(ckpt_paths["d_d.ckpt"]), segmentor_ckpt=str(ckpt_paths["linear-segmentor.ckpt"]), map_location="cpu")
        prov["load_from_checkpoint_s"] = round(time.time() - tl, 2)
        model.eval()

        assert dd_state is not None
        msd = model.state_dict()
        bad = sorted(k for k in dd_state if k not in msd or msd[k].dtype != dd_state[k].dtype
                     or msd[k].shape != dd_state[k].shape or not torch.equal(msd[k], dd_state[k]))
        bad += sorted(f"+{k}" for k in msd if k not in dd_state)
        prov["state_dict_eq_d_d"] = not bad
        prov["n_state_tensors"] = len(msd)
        if bad:
            raise LoadGuardError(f"model weights != hash-verified d_d.ckpt ({len(bad)} keys, e.g. {bad[:5]})")
        del dd_state, msd

        dino = model.segmentor.backbone.dinov2
        dino_file = Path(inspect.getfile(type(dino))).resolve()
        prov["dinov2_class_file"] = str(dino_file)
        prov["dinov2_from_pinned_hub"] = DINO_REPO_DIR.resolve() in dino_file.parents
        user_hub = USER_HUB.resolve()
        prov["modules_from_user_hub"] = sorted(
            m for m, mod in list(sys.modules.items())
            if (f := getattr(mod, "__file__", None)) and Path(f).resolve().is_relative_to(user_hub))
        n, dig, pyc = git_blob_tree_digest(DINO_REPO_DIR)
        prov["dinov2_tree_post"] = {"n_files": n, "digest": dig, "pycache": pyc}
        if not prov["dinov2_from_pinned_hub"] or prov["modules_from_user_hub"]:
            raise LoadGuardError(f"DINOv2 not from the pinned hub: {dino_file}; user-hub modules "
                                 f"{prov['modules_from_user_hub']}")
        if (n, dig, pyc) != (DINO_TREE_NFILES, DINO_TREE_DIGEST, []):
            raise LoadGuardError(f"DINOv2 hub tree changed during load: {prov['dinov2_tree_post']}")
        prov["network_attempts_blocked"] = blocked_attempts()

        hp = model.hparams
        transform = SemanticSegmentationDataModule(hp).get_transformations().road_anomaly
        prov["transform"] = repr(transform)

        # Upstream evaluates with Trainer(precision='32') and torch's default float32 settings.
        prov["float32_matmul_precision"] = torch.get_float32_matmul_precision()
        prov["cuda_matmul_allow_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
        prov["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
        prov["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
        if prov["float32_matmul_precision"] != "highest" or prov["cuda_matmul_allow_tf32"]:
            raise LoadGuardError("float32 matmul precision differs from torch defaults used by upstream eval")

        dev = torch.device(device)
        prov["vram_fraction"] = None
        if dev.type == "cuda" and apply_budget:
            from roadobs.profiling import apply_vram_budget

            prov["vram_fraction"] = apply_vram_budget(dev)
        model.to(dev)
        if any(m.training for m in model.modules()):
            raise LoadGuardError("some submodule is still in train mode")

        prov.update(
            torch=torch.__version__, device=str(dev), n_params=sum(p.numel() for p in model.parameters()),
            eval_window=list(hp.SOLVER.EVAL_WINDOW_SIZE), eval_stride=list(hp.SOLVER.EVAL_STRIDE),
            num_classes=int(model.segmentor.hparams.MODEL.NUM_CLASSES), ignore_index=int(hp.MODEL.IGNORE_INDEX),
            ood_head_classes=int(hp.MODEL.OOD_HEAD.NUM_CLASSES), load_total_s=round(time.time() - t0, 2),
        )
        if dev.type == "cuda":
            prov["gpu_name"] = torch.cuda.get_device_name(dev)

        runner = cls(model=model, transform=transform, device=dev, window=tuple(hp.SOLVER.EVAL_WINDOW_SIZE),
                     stride=tuple(hp.SOLVER.EVAL_STRIDE), num_classes=prov["num_classes"],
                     ignore_index=prov["ignore_index"], provenance=prov)
        model.register_forward_pre_hook(runner._count_forward)
        return runner

    def _count_forward(self, _module: Any, _args: Any) -> None:
        self._n_forward += 1

    # -- inference -----------------------------------------------------------------------
    def score(self, image_rgb: np.ndarray) -> UEMScores:
        """UEM D-D score maps for one RGB uint8 image (H, W, 3); exactly ``OoDSegmentationModel.test_step``."""
        import torch

        if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"expected HxWx3 uint8 RGB, got {image_rgb.dtype} {image_rgb.shape}")
        h, w = image_rgb.shape[:2]
        n_expected = check_window_geometry(h, w, self.window, self.stride)

        with torch.inference_mode():
            x = self.transform(image=image_rgb)["image"].unsqueeze(0).to(self.device)
            self._n_forward = 0
            out = self.model.sliding_window_inference(
                x, (1, h, w), num_classes=self.num_classes, window_size=self.window, stride=self.stride,
                return_ood=True)
            n_windows = self._n_forward
            ood = out.ood_score[:, 1]
            idd_under_ood = out.ood_score[:, 0]
            idd, sem_argmax = out.sem_seg.max(dim=1)
            llr = ood - idd - idd_under_ood
            sem_argmax_u8 = sem_argmax[0].to(torch.uint8)
            del out, x, sem_argmax

        if n_windows != n_expected:
            raise RuntimeError(f"{n_windows} forward calls != {n_expected} upstream windows")
        maps = {"llr": llr[0], "ood": ood[0], "idd_max_logit": idd[0], "idd_under_ood": idd_under_ood[0]}
        for k, v in maps.items():
            if tuple(v.shape) != (h, w) or v.dtype != torch.float32:
                raise RuntimeError(f"{k}: shape {tuple(v.shape)} dtype {v.dtype}, expected ({h}, {w}) float32")
            if not bool(torch.isfinite(v).all()):
                raise FloatingPointError(f"{k}: non-finite values in the score map")
        if tuple(sem_argmax_u8.shape) != (h, w) or sem_argmax_u8.dtype != torch.uint8:
            raise RuntimeError(f"sem_argmax: shape {tuple(sem_argmax_u8.shape)} dtype {sem_argmax_u8.dtype}")
        return UEMScores(n_windows=n_windows, sem_argmax=sem_argmax_u8, **maps)
