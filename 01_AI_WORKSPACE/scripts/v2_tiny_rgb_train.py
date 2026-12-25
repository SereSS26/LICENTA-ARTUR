#!/usr/bin/env python3
"""V2-S2 P0 · Tiny RGB Obstacle Detector training (``V2-21`` / ``V2-06-tiny-detector``; audit #74 corr. 5).

Trains ``roadobs.tiny_rgb.TinyRGBDetector`` on ``roadobs.train_paste.TrainPasteSampler`` role ``train_fit`` only
(Cityscapes train cities of the DEC-010 ``train_fit`` role + COCO train2017 OOD donors of the same role). Validation
= role ``train_val`` at the **constant** epoch ``VAL_EPOCH`` (identical frames + pastes at every validation pass and
in every run with the same ``val_seed``); the SHA-256 of the validation set (image ids + raw rgb / target / label
bytes) is logged and re-checked at every pass.

AMD-V2-S2-TINY-01 (a): every ``val/*`` number is **in-generator** (``generator_overlap: true``, run tag
``in-generator``): it uses the training generator and is never sufficient for PREREG_V2 §4 or for promotion. The
kill-gate vs ``E05`` is evaluated later on real obstacles (RA-60 once per version, after the N1 null control; LaF
``E28`` decisive). No LaF / CONFIRM / HOLDOUT / SOS / DEV-synth / TRAIN-CAL frame is opened here (the sampler's
``_check_train_path`` guard refuses any non-role path).

Forge (DEC-009): one ``ForgeRun`` kept open for the whole GPU run (``stats_pid`` = this process, 5 s sampling), dense
``train/*`` + ``sys/*`` curves per ``--log-every`` steps, ``val/*`` per ``--val-every`` steps (+ step 0), PR curve
table, logit distributions and ``wandb.Image`` panels (RGB | GT | anomaly map). Exceptions (incl. CUDA OOM) tag the
run ``negative`` (+ ``oom``) through ``ForgeRun.__exit__``. Stage ``debug`` + an explicit clean-tree / verified-hash
guard (training run, not an evaluation; precedent ``method_g_fit``). The produced checkpoint's SHA-256 is recorded
as ``out_ckpt_sha256`` (``ckpt_sha256`` is the contract key of the *input* checkpoints = none).

Subcommands: ``train`` (GPU job through ``scripts/gpu_queue_runner.py``), ``self-test`` (CPU, real data, the full
ForgeRun path in ``mode="disabled"``)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[1]
if str(WS / "src") not in sys.path:
    sys.path.insert(0, str(WS / "src"))

TASK = "V2-06-tiny-detector"
SPLIT = "TRAIN-paste-v1"
VAL_EPOCH = 0                      # constant: the validation set never changes with the training epoch
LOGIT_LO, LOGIT_HI, N_HIST = -16.0, 16.0, 4096
MIN_FP_AREA = 10                   # predicted components smaller than this are not counted as FP (speckle)
HIT_FRAC = 0.5                     # GT component "hit" = >= 50 % of its pixels >= t_op (AMD-V2-S2-TINY-01 (c))
BIN_EDGES = ((50, 256), (256, 1024), (1024, 4096), (4096, 1 << 62))
BIN_NAMES = ("50_256", "256_1024", "1024_4096", "4096_inf")
CKPT_DIR = WS / "checkpoints" / "v2_tiny_rgb"
RESULT_DIR = WS / "results" / "v2" / "tiny_rgb"


@dataclass(frozen=True)
class TrainCfg:
    steps: int = 6000
    batch: int = 12
    crop_h: int = 512
    crop_w: int = 1024
    lr: float = 2e-3
    weight_decay: float = 1e-4
    warmup: int = 300
    grad_clip: float = 5.0
    dice_w: float = 0.5
    train_seed: int = 20261225
    val_seed: int = 20261226
    n_val: int = 296
    val_every: int = 1000
    log_every: int = 10
    n_panels: int = 4
    workers: int = 12
    pos_crop_prob: float = 0.8
    hflip_prob: float = 0.5
    amp_bf16: bool = True
    cs_obj_prob: float = 0.0          # pilot2: fraction of positive pastes from other-frame Cityscapes non-road
    n1_neg_prob: float = 0.0          # pilot2: prob of adding N1 road-on-road hard negatives (target=0)
    joint_domain_rand: bool = False   # pilot2: joint post-paste scale/color/gamma/blur/noise/JPEG randomization


def _worker_init(_worker_id: int) -> None:
    """Fix pilot1 CPU thread oversubscription across DataLoader workers."""
    try:
        import cv2
        cv2.setNumThreads(0)
    except Exception:
        pass
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def apply_joint_domain_rand(rgb: np.ndarray, target: np.ndarray, cfg: TrainCfg,
                            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Apply identical post-paste photometric, scale, blur, noise, and JPEG degradation to the WHOLE composite crop
    so road and pasted obstacles share one unified camera/compression domain (breaks COCO-vs-Cityscapes shortcut)."""
    import cv2

    img = rgb.astype(np.float32)
    # 1) Joint brightness / contrast / channel gain / gamma / optional desaturation
    alpha_c = float(rng.uniform(0.70, 1.35))
    beta_b = float(rng.uniform(-28.0, 28.0))
    ch_gain = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
    img = (img - 127.5) * alpha_c + 127.5 + beta_b
    img = img * ch_gain
    img = np.clip(img, 0.0, 255.0)
    gamma = float(rng.uniform(0.65, 1.55))
    img = 255.0 * np.power(img / 255.0, gamma)
    if rng.random() < 0.25:
        gray = img.mean(axis=2, keepdims=True)
        sat = float(rng.uniform(0.25, 1.35))
        img = gray + sat * (img - gray)
    # 2) Joint mild optical blur
    if rng.random() < 0.40:
        sig = float(rng.uniform(0.3, 1.2))
        img = cv2.GaussianBlur(img, (0, 0), sig)
    # 3) Joint sensor noise
    if rng.random() < 0.50:
        ns = float(rng.uniform(1.0, 5.0))
        img = img + rng.normal(0.0, ns, img.shape).astype(np.float32)
    out = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    # 4) Joint JPEG compression round-trip (eliminates JPEG-vs-PNG domain cues)
    if rng.random() < 0.65:
        qual = int(rng.integers(35, 93))
        ok, enc = cv2.imencode(".jpg", out[..., ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), qual])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec[..., ::-1].copy()
    return out, target


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ data
def crop_box(meta: dict[str, Any], shape: tuple[int, int], cfg: TrainCfg, rng: np.random.Generator) -> tuple[int, int]:
    """Top-left of a ``crop_h x crop_w`` crop; with ``pos_crop_prob`` centred (jittered) on a placed paste."""
    h, w = shape
    ch, cw = min(cfg.crop_h, h), min(cfg.crop_w, w)
    placed = [p for p in meta.get("pastes", []) if not p.get("dropped")]
    if placed and rng.random() < cfg.pos_crop_prob:
        p = placed[int(rng.integers(len(placed)))]
        cy, cx = p["yx"][0] + int(rng.integers(-ch // 3, ch // 3 + 1)), p["yx"][1] + int(rng.integers(-cw // 3, cw // 3 + 1))
        y0, x0 = cy - ch // 2, cx - cw // 2
    else:
        y0, x0 = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    return int(np.clip(y0, 0, h - ch)), int(np.clip(x0, 0, w - cw))


class TrainSet:
    """Map-style dataset: global sample ``k`` -> (epoch, permuted frame index) -> paste sample -> crop (+ flip).
    Deterministic in (train_seed, k); the sampler is created lazily in each DataLoader worker."""

    def __init__(self, cfg: TrainCfg, role: str = "train_fit") -> None:
        self.cfg, self.role, self._s = cfg, role, None
        from roadobs.train_paste import load_train_splits

        self.n_frames = len(load_train_splits()["cityscapes"][role]["items"])

    def sampler(self) -> Any:
        if self._s is None:
            from roadobs.train_paste import PasteConfig, TrainPasteSampler

            pcfg = PasteConfig(cs_obj_prob=self.cfg.cs_obj_prob, n1_neg_prob=self.cfg.n1_neg_prob)
            self._s = TrainPasteSampler(self.role, seed=self.cfg.train_seed, cfg=pcfg)
        return self._s

    def __len__(self) -> int:
        return self.cfg.steps * self.cfg.batch

    def locate(self, k: int) -> tuple[int, int]:
        epoch, pos = divmod(int(k), self.n_frames)
        perm = np.random.default_rng([self.cfg.train_seed, epoch, 99]).permutation(self.n_frames)
        return epoch, int(perm[pos])

    def __getitem__(self, k: int) -> dict[str, Any]:
        import torch

        epoch, idx = self.locate(k)
        rgb, target, _lab, meta = self.sampler().sample(epoch, idx)
        rng = np.random.default_rng([self.cfg.train_seed, epoch, idx, 7])
        if self.cfg.joint_domain_rand:
            import cv2
            # Multi-scale crop (0.65x..1.35x) resized back to (crop_h, crop_w) for cross-resolution transfer (RA-60/LaF)
            scale = float(rng.uniform(0.65, 1.35))
            sh = int(np.clip(round(self.cfg.crop_h * scale), 256, target.shape[0]))
            sw = int(np.clip(round(self.cfg.crop_w * scale), 512, target.shape[1]))
            sub_cfg = replace(self.cfg, crop_h=sh, crop_w=sw)
            y0, x0 = crop_box(meta, target.shape, sub_cfg, rng)
            rgb = cv2.resize(rgb[y0:y0 + sh, x0:x0 + sw], (self.cfg.crop_w, self.cfg.crop_h), interpolation=cv2.INTER_LINEAR)
            target = cv2.resize(target[y0:y0 + sh, x0:x0 + sw], (self.cfg.crop_w, self.cfg.crop_h), interpolation=cv2.INTER_NEAREST)
        else:
            y0, x0 = crop_box(meta, target.shape, self.cfg, rng)
            sl = (slice(y0, y0 + min(self.cfg.crop_h, target.shape[0])), slice(x0, x0 + min(self.cfg.crop_w, target.shape[1])))
            rgb, target = rgb[sl], target[sl]
        if rng.random() < self.cfg.hflip_prob:
            rgb, target = rgb[:, ::-1], target[:, ::-1]
        if self.cfg.joint_domain_rand:
            rgb, target = apply_joint_domain_rand(rgb, target, self.cfg, rng)
        return {"rgb": torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))),
                "target": torch.from_numpy(np.ascontiguousarray(target)), "k": int(k), "epoch": epoch, "index": idx}


class ValSet:
    """``train_val`` at the constant ``VAL_EPOCH``; returns full frames + a per-frame digest of the raw bytes."""

    def __init__(self, cfg: TrainCfg) -> None:
        self.cfg, self._s = cfg, None

    def sampler(self) -> Any:
        if self._s is None:
            from roadobs.train_paste import TrainPasteSampler

            self._s = TrainPasteSampler("train_val", seed=self.cfg.val_seed)
        return self._s

    def __len__(self) -> int:
        return self.cfg.n_val

    def __getitem__(self, i: int) -> dict[str, Any]:
        import torch

        rgb, target, lab, meta = self.sampler().sample(VAL_EPOCH, int(i))
        h = hashlib.sha256()
        for part in (meta["image_id"].encode(), rgb.tobytes(), target.tobytes(), lab.tobytes()):
            h.update(sha256_bytes(part).encode())
        n_placed = sum(1 for p in meta["pastes"] if not p.get("dropped"))
        return {"rgb": torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))),
                "target": torch.from_numpy(target), "label": torch.from_numpy(lab), "digest": h.hexdigest(),
                "image_id": meta["image_id"], "n_placed": n_placed, "i": int(i)}


def val_set_sha256(digests: list[str]) -> str:
    return sha256_bytes("".join(f"{i}:{d}\n" for i, d in enumerate(digests)).encode())


# ------------------------------------------------------------------------------------------------ loss / metrics
def loss_fn(logits: Any, target: Any, dice_w: float) -> Any:
    """Mean BCE over valid pixels (target != 255) + ``dice_w`` * (1 - soft Dice over the valid pixels of the batch)."""
    import torch
    from torch.nn import functional as F

    lg = logits.float().squeeze(1)
    valid = target != 255
    y = (target == 1).float()
    bce = F.binary_cross_entropy_with_logits(lg, y, reduction="none")
    n = valid.sum().clamp_min(1)
    loss = (bce * valid).sum() / n
    if dice_w > 0:
        p = torch.sigmoid(lg) * valid
        yv = y * valid
        dice = (2 * (p * yv).sum() + 1.0) / (p.sum() + yv.sum() + 1.0)
        loss = loss + dice_w * (1 - dice)
    return loss


def hist_update(hp: Any, hn: Any, logits: Any, label: Any) -> None:
    """Pixel histograms on road (label 0 = negative) + obstacle (label 1 = positive); void (255) excluded."""
    import torch

    lg = logits.float().reshape(-1).clamp(LOGIT_LO, LOGIT_HI - 1e-4)
    lb = label.reshape(-1)
    idx = ((lg - LOGIT_LO) / (LOGIT_HI - LOGIT_LO) * N_HIST).long().clamp(0, N_HIST - 1)
    hp += torch.bincount(idx[lb == 1], minlength=N_HIST)
    hn += torch.bincount(idx[lb == 0], minlength=N_HIST)


def hist_metrics(hp: np.ndarray, hn: np.ndarray) -> dict[str, float]:
    """AP / FPR95 / best pixel F1 + its threshold (lower bin edge) from the binned histograms (ties within a bin =
    one threshold). ``t_op`` = threshold of the best pixel F1."""
    hp, hn = np.asarray(hp, np.float64), np.asarray(hn, np.float64)
    P, N = hp.sum(), hn.sum()
    if P == 0 or N == 0:
        return {"AP": float("nan"), "FPR95": float("nan"), "pix_f1": float("nan"), "t_op": float("nan")}
    tp, fp = np.cumsum(hp[::-1]), np.cumsum(hn[::-1])          # threshold = lower edge of bin, descending
    rec, prec = tp / P, tp / np.maximum(tp + fp, 1e-12)
    d_rec = np.diff(np.concatenate([[0.0], rec]))
    ap = float((d_rec * prec).sum())
    fpr = fp / N
    i95 = int(np.searchsorted(rec, 0.95 - 1e-12))
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    j = int(np.argmax(f1))
    edges_desc = (LOGIT_LO + np.arange(N_HIST) * (LOGIT_HI - LOGIT_LO) / N_HIST)[::-1]
    return {"AP": ap, "FPR95": float(fpr[min(i95, len(fpr) - 1)]), "pix_f1": float(f1[j]), "t_op": float(edges_desc[j])}


def pr_rows(hp: np.ndarray, hn: np.ndarray, n_rows: int = 200) -> list[dict[str, float]]:
    hp, hn = np.asarray(hp, np.float64), np.asarray(hn, np.float64)
    P, N = max(hp.sum(), 1.0), max(hn.sum(), 1.0)
    tp, fp = np.cumsum(hp[::-1]), np.cumsum(hn[::-1])
    edges_desc = (LOGIT_LO + np.arange(N_HIST) * (LOGIT_HI - LOGIT_LO) / N_HIST)[::-1]
    keep = np.unique(np.linspace(0, N_HIST - 1, n_rows).astype(int))
    return [{"logit_thr": float(edges_desc[i]), "recall": float(tp[i] / P), "precision": float(tp[i] / max(tp[i] + fp[i], 1e-12)),
             "fpr": float(fp[i] / N)} for i in keep]


def frame_components(logit: np.ndarray, label: np.ndarray, t_op: float) -> dict[str, Any]:
    """Component statistics on one frame at ``t_op``: GT components (label 1, 8-connected) with area bin + hit flag;
    predicted components (logit >= t_op on road / obstacle pixels, area >= MIN_FP_AREA) split TP (touch GT) / FP."""
    from scipy import ndimage

    st = np.ones((3, 3), bool)
    gt = label == 1
    pred = (logit >= t_op) & (label != 255)
    g_lab, n_g = ndimage.label(gt, structure=st)
    hits: list[tuple[int, bool]] = []
    if n_g:
        area = np.bincount(g_lab.ravel(), minlength=n_g + 1)[1:]
        on = np.bincount(g_lab.ravel(), weights=pred.ravel(), minlength=n_g + 1)[1:]
        hits = [(int(a), bool(o >= HIT_FRAC * a)) for a, o in zip(area, on, strict=True)]
    p_lab, n_p = ndimage.label(pred, structure=st)
    n_tp = n_fp = 0
    if n_p:
        p_area = np.bincount(p_lab.ravel(), minlength=n_p + 1)[1:]
        p_gt = np.bincount(p_lab.ravel(), weights=gt.ravel(), minlength=n_p + 1)[1:]
        big = p_area >= MIN_FP_AREA
        n_tp, n_fp = int((big & (p_gt > 0)).sum()), int((big & (p_gt == 0)).sum())
    n_hit = sum(h for _, h in hits)
    rec = n_hit / len(hits) if hits else float("nan")
    prec = n_tp / (n_tp + n_fp) if (n_tp + n_fp) else float("nan")
    if hits or n_tp + n_fp:
        r, p = (0.0 if math.isnan(rec) else rec), (0.0 if math.isnan(prec) else prec)
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    else:
        f1 = float("nan")
    return {"gt": hits, "n_tp": n_tp, "n_fp": n_fp, "f1": f1}


def component_metrics(per_frame: list[dict[str, Any]], n_placed: list[int]) -> dict[str, float]:
    out: dict[str, float] = {}
    allg = [g for f in per_frame for g in f["gt"]]
    for (lo, hi), nm in zip(BIN_EDGES, BIN_NAMES, strict=True):
        b = [h for a, h in allg if lo <= a < hi]
        out[f"recall_{nm}"] = float(np.mean(b)) if b else float("nan")
        out[f"n_gt_{nm}"] = len(b)
    out["recall_all"] = float(np.mean([h for _, h in allg])) if allg else float("nan")
    out["fp_per_frame"] = float(np.mean([f["n_fp"] for f in per_frame])) if per_frame else float("nan")
    clean = [f["n_fp"] for f, n in zip(per_frame, n_placed, strict=True) if n == 0]
    out["fp_per_clean_frame"] = float(np.mean(clean)) if clean else float("nan")
    out["n_clean_frames"] = len(clean)
    f1s = [f["f1"] for f in per_frame if not math.isnan(f["f1"])]
    out["f1_mean"] = float(np.mean(f1s)) if f1s else float("nan")
    return out


# ------------------------------------------------------------------------------------------------ validation
def panel(rgb: np.ndarray, label: np.ndarray, logit: np.ndarray) -> np.ndarray:
    """RGB | RGB + GT (red; void dimmed) | anomaly map sigmoid(logit) (grey), each at half resolution."""
    rgb2 = rgb[::2, ::2].astype(np.float32)
    lab2 = label[::2, ::2]
    gt = rgb2.copy()
    gt[lab2 == 255] *= 0.4
    gt[lab2 == 1] = 0.3 * gt[lab2 == 1] + 0.7 * np.array([255, 0, 0], np.float32)
    s = 1.0 / (1.0 + np.exp(-logit[::2, ::2].astype(np.float32)))
    heat = np.repeat((s * 255.0)[..., None], 3, axis=2)
    return np.concatenate([rgb2, gt, heat], axis=1).clip(0, 255).astype(np.uint8)


def run_validation(model: Any, cfg: TrainCfg, device: Any, loader_kw: dict[str, Any]) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    model.eval()
    hp = torch.zeros(N_HIST, dtype=torch.long, device=device)
    hn = torch.zeros(N_HIST, dtype=torch.long, device=device)
    logits_cpu: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    digests, ids, n_placed, losses, panels = [], [], [], [], []
    hist_pos, hist_neg = None, None
    dl = DataLoader(ValSet(cfg), batch_size=1, shuffle=False, **loader_kw)
    with torch.no_grad():
        for b in dl:
            x = b["rgb"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.amp_bf16 and device.type == "cuda"):
                lg = model(x)
            lg = lg.float()
            if not bool(torch.isfinite(lg).all()):
                raise FloatingPointError(f"non-finite val logits on {b['image_id'][0]}")
            t = b["target"].to(device)
            losses.append(float(loss_fn(lg, t, cfg.dice_w)))
            lab = b["label"].to(device)
            hist_update(hp, hn, lg, lab)
            lg_np = lg[0, 0].cpu().numpy().astype(np.float16)
            logits_cpu.append(lg_np)
            labels.append(b["label"][0].numpy())
            digests.append(b["digest"][0])
            ids.append(b["image_id"][0])
            n_placed.append(int(b["n_placed"][0]))
            if len(panels) < cfg.n_panels and int(b["n_placed"][0]) > 0:
                panels.append((b["image_id"][0], panel(b["rgb"][0].numpy().transpose(1, 2, 0), labels[-1], lg_np)))
    hpn, hnn = hp.cpu().numpy(), hn.cpu().numpy()
    pm = hist_metrics(hpn, hnn)
    t_op = pm["t_op"] if not math.isnan(pm["t_op"]) else 0.0
    per_frame = [frame_components(lg.astype(np.float32), lb, t_op) for lg, lb in zip(logits_cpu, labels, strict=True)]
    cm = component_metrics(per_frame, n_placed)
    per_image = [{"i": i, "image_id": iid, "n_placed": n, "n_gt": len(f["gt"]), "n_hit": int(sum(h for _, h in f["gt"])),
                  "n_tp_pred": f["n_tp"], "n_fp_pred": f["n_fp"], "f1": f["f1"]}
                 for i, (iid, n, f) in enumerate(zip(ids, n_placed, per_frame, strict=True))]
    model.train()
    return {"loss": float(np.mean(losses)), **pm, **cm, "n_evaluated": len(ids), "val_set_sha256": val_set_sha256(digests),
            "hist_pos": hpn, "hist_neg": hnn, "panels": panels, "per_image": per_image}


# ------------------------------------------------------------------------------------------------ provenance / forge
def git_head_clean() -> tuple[str, bool]:
    sha = subprocess.run(["git", "-C", str(WS), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    st = subprocess.run(["git", "-C", str(WS), "status", "--porcelain", "--untracked-files=all", "--", "."],
                        capture_output=True, text=True, check=True).stdout
    return sha, not st.strip()


def pins() -> dict[str, Any]:
    from roadobs import train_paste as tp

    return {"train_splits_sha256": tp.TRAIN_SPLITS_SHA256, "ood_seg_tree_sha256_pin": tp.OOD_SEG_TREE_SHA256,
            "ood_seg_n_files_pin": tp.OOD_SEG_N_FILES, "train_paste_sha256": sha256_file(WS / "src/roadobs/train_paste.py"),
            "tiny_rgb_sha256": sha256_file(WS / "src/roadobs/tiny_rgb.py"), "script_sha256": sha256_file(Path(__file__)),
            "g2_devsynth_build_sha256": sha256_file(WS / "scripts/g2_devsynth_build.py"),
            "paste_cfg": asdict(tp.PasteConfig())}


def forge_config(cfg: TrainCfg, reserved: set[str], extra: dict[str, Any]) -> dict[str, Any]:
    """User config for ForgeRun; keys clashing with the contract keys are prefixed ``cfg_`` (forgerun traps)."""
    raw = {**asdict(cfg), **extra}
    return {(f"cfg_{k}" if k in reserved else k): v for k, v in raw.items()}


CONTRACT_KEYS = {"stage", "task_id", "agent", "split", "prereg_id", "seed", "queue_job_id", "python", "wandb_version"}


def to_summary(m: dict[str, Any], prefix: str) -> tuple[dict[str, float], list[str]]:
    out, nan = {}, []
    for k, v in m.items():
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            continue
        fv = float(v)
        key = f"{prefix}{k}"
        if not math.isfinite(fv):
            fv = float("nan")
            nan.append(key)
        out[key] = fv
    return out, nan


# ------------------------------------------------------------------------------------------------ training
def lr_at(step: int, cfg: TrainCfg) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    q = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, q)))


def train(cfg: TrainCfg, *, mode: str, task_id: str, allow_dirty: bool, agent: str = "claude",
          run_dir: Path | None = None, ckpt_dir: Path = CKPT_DIR, result_dir: Path = RESULT_DIR,
          device_name: str | None = None, verify_tree: bool = True,
          log_spy: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    from roadobs import train_paste as tp
    from roadobs.tiny_rgb import TinyRGBDetector, n_params
    from roadobs.tracking import ForgeRun, collect_provenance, sha256_file as tsha

    head, clean = git_head_clean()
    if not clean and not allow_dirty:
        raise SystemExit("v2_tiny_rgb_train: git tree not clean (commit before submitting; --allow-dirty = self-test only)")
    prov = collect_provenance(manifest_path=WS / tp.SPLITS_REL)
    if not prov.hashes_verified:
        raise SystemExit(f"v2_tiny_rgb_train: eval/ + manifests/ hashes not verified: {list(prov.hash_problems)}")
    if prov.manifest_sha256 != tp.TRAIN_SPLITS_SHA256:
        raise SystemExit("v2_tiny_rgb_train: train_splits_v1.json SHA != DEC-010 pin")
    tree = tp.verify_ood_seg_tree() if verify_tree else {"ood_seg_tree_sha256": "SKIPPED(self-test)", "ood_seg_n_files": -1}
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg.train_seed)
    model = TinyRGBDetector().to(device)
    npar = n_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    job_id = os.environ.get("ROADOBS_JOB_ID", "manual")
    tag = f"{task_id}-{head[:7]}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    reserved = set(prov.as_config()) | CONTRACT_KEYS
    extra = {**pins(), **tree, "worker_git_sha": head, "worker_git_clean": clean, "n_params": npar,
             "result_label": "in-generator", "generator_overlap": True, "amd": "AMD-V2-S2-TINY-01",
             "train_role": "train_fit", "val_role": "train_val", "val_epoch": VAL_EPOCH, "hit_frac": HIT_FRAC,
             "min_fp_area": MIN_FP_AREA, "logit_hist": [LOGIT_LO, LOGIT_HI, N_HIST], "device": str(device),
             "torch_version": torch.__version__, "checkpoint_rule": "last step (no selection on val)",
             "forge_session": "live for the whole training process (DEC-009, stats_pid=os.getpid(), 5 s sampling)",
             "eval_scope_note": "training run: n_manifest = n_val frames of train_val (in-generator), not an evaluation"}
    tags = ("group:V2-06-tiny-detector", "in-generator", "forge:live", "amd:AMD-V2-S2-TINY-01", "tier:EXPLORE")
    lkw: dict[str, Any] = {"num_workers": cfg.workers, "pin_memory": device.type == "cuda"}
    if cfg.workers:
        lkw.update(persistent_workers=False, prefetch_factor=4, worker_init_fn=_worker_init)
    vkw = {"num_workers": cfg.workers, "pin_memory": False, **({"prefetch_factor": 2, "worker_init_fn": _worker_init} if cfg.workers else {})}
    history: list[dict[str, Any]] = []
    result: dict[str, Any] = {}
    with ForgeRun(stage="debug", task_id=task_id, agent=agent, split=SPLIT, prereg_id="PREREG_V2", provenance=prov,
                  seed=cfg.train_seed, config=forge_config(cfg, reserved, extra), tags=tags, mode=mode,  # type: ignore[arg-type]
                  run_dir=run_dir, stats_pid=os.getpid(), stats_sampling_interval=5.0) as frun:
        import wandb

        def flog(m: dict[str, Any], step: int) -> None:
            if log_spy is not None:
                log_spy.append({"step": step, **m})
            frun.log(m, step=step)

        def do_val(step: int) -> dict[str, Any]:
            t0 = time.time()
            v = run_validation(model, cfg, device, vkw)
            if history and v["val_set_sha256"] != history[0]["val_set_sha256"]:
                raise RuntimeError("validation set changed between passes (VAL_EPOCH must be constant)")
            sc, _nan = to_summary({k: v[k] for k in ("loss", "AP", "FPR95", "pix_f1", "t_op", "f1_mean", "recall_50_256",
                                                    "recall_256_1024", "recall_1024_4096", "recall_4096_inf", "recall_all",
                                                    "fp_per_frame", "fp_per_clean_frame")}, "val/")
            sc = {k: x for k, x in sc.items() if math.isfinite(x)}
            sc["val/s"] = time.time() - t0
            flog(sc, step)
            try:
                edges = np.linspace(LOGIT_LO, LOGIT_HI, N_HIST + 1)
                frun.run.log({"val/panels": [wandb.Image(p, caption=f"{iid} step {step} | RGB | GT | sigmoid(logit)")
                                             for iid, p in v["panels"]],
                              "val/logit_hist_pos": wandb.Histogram(np_histogram=(v["hist_pos"].reshape(-1, 16).sum(1), edges[::16])),
                              "val/logit_hist_neg": wandb.Histogram(np_histogram=(v["hist_neg"].reshape(-1, 16).sum(1), edges[::16]))},
                             step=step)
            except Exception as exc:  # noqa: BLE001 - visuals are additive (disabled mode has no media backend)
                print(f"[tiny] panel/histogram logging skipped: {exc}", flush=True)
            history.append({"step": step, "val_set_sha256": v["val_set_sha256"],
                            **{k: x for k, x in v.items() if isinstance(x, (int, float)) and not isinstance(x, bool)}})
            if step == 0:
                try:
                    frun.run.config.update({"val_set_sha256": v["val_set_sha256"], "n_val_evaluated": v["n_evaluated"]},
                                           allow_val_change=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"[tiny] config update skipped: {exc}", flush=True)
            print(f"[tiny] val step {step}: AP {v['AP']:.4f} FPR95 {v['FPR95']:.4f} f1_mean {v['f1_mean']:.3f} "
                  f"r50_256 {v['recall_50_256']:.3f} fp/frame {v['fp_per_frame']:.2f} ({time.time() - t0:.0f} s)", flush=True)
            return v

        v = do_val(0)
        dl = DataLoader(TrainSet(cfg), batch_size=cfg.batch, shuffle=False, drop_last=True, **lkw)
        model.train()
        step, t_data = 0, time.time()
        seen_k: list[int] = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for b in dl:
            data_ms = (time.time() - t_data) * 1e3
            t0 = time.time()
            for g in opt.param_groups:
                g["lr"] = lr_at(step, cfg)
            x, t = b["rgb"].to(device, non_blocking=True), b["target"].to(device, non_blocking=True)
            if log_spy is not None:
                seen_k.extend(int(k) for k in b["k"])
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.amp_bf16 and device.type == "cuda"):
                lg = model(x)
            loss = loss_fn(lg, t, cfg.dice_w)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite training loss at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            step += 1
            if step % cfg.log_every == 0 or step == cfg.steps:
                m = {"train/loss": float(loss.detach()), "train/lr": opt.param_groups[0]["lr"], "train/grad_norm": gn,
                     "train/pos_frac": float(((t == 1).sum() / (t != 255).sum().clamp_min(1))),
                     "sys/step_ms": (time.time() - t0) * 1e3, "sys/data_ms": data_ms, "train/epoch": step * cfg.batch / dl.dataset.n_frames}  # type: ignore[attr-defined]
                if device.type == "cuda":
                    m["sys/vram_alloc_gib"] = torch.cuda.memory_allocated() / 2**30
                    m["sys/vram_reserved_gib"] = torch.cuda.memory_reserved() / 2**30
                flog(m, step)
            if step % cfg.val_every == 0 or step == cfg.steps:
                v = do_val(step)
            t_data = time.time()
            if step >= cfg.steps:
                break
        if step != cfg.steps:
            raise RuntimeError(f"training stopped at step {step} != {cfg.steps}")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ck = ckpt_dir / f"{tag}.pt"
        torch.save({"state_dict": {k: x.detach().cpu() for k, x in model.state_dict().items()}, "train_cfg": asdict(cfg),
                    "step": step, "worker_git_sha": head, "val_set_sha256": v["val_set_sha256"], "pins": pins()}, ck)
        ck_sha = tsha(ck)
        summ, nan_keys = to_summary({k: v[k] for k in ("loss", "AP", "FPR95", "pix_f1", "t_op", "f1_mean", "recall_50_256",
                                                      "recall_256_1024", "recall_1024_4096", "recall_4096_inf", "recall_all",
                                                      "fp_per_frame", "fp_per_clean_frame", "n_clean_frames",
                                                      "n_gt_50_256", "n_gt_256_1024", "n_gt_1024_4096", "n_gt_4096_inf")},
                                    "final_val_")
        summ.update({"steps_done": step, "n_params": npar, "train_samples": step * cfg.batch,
                     "vram_peak_alloc_gib": (torch.cuda.max_memory_allocated() / 2**30) if device.type == "cuda" else 0.0,
                     "vram_peak_reserved_gib": (torch.cuda.max_memory_reserved() / 2**30) if device.type == "cuda" else 0.0,
                     "generator_overlap": 1})
        result_dir.mkdir(parents=True, exist_ok=True)
        out_json = result_dir / f"{tag}.json"
        result = {"task_id": task_id, "job_id": job_id, "tag": tag, "worker_git_sha": head, "worker_git_clean": clean,
                  "train_cfg": asdict(cfg), "pins": pins(), "ood_seg_tree": tree, "n_params": npar,
                  "out_ckpt": str(ck.relative_to(WS)) if ck.is_relative_to(WS) else str(ck), "out_ckpt_sha256": ck_sha,
                  "val_set_sha256": v["val_set_sha256"], "result_label": "in-generator", "generator_overlap": True,
                  "amd": "AMD-V2-S2-TINY-01", "history": history, "final_summary": summ, "nan_keys": nan_keys,
                  "final_pr": pr_rows(v["hist_pos"], v["hist_neg"]), "final_per_image": v["per_image"],
                  "forge_run_id": frun.run_id, "forge_mode": mode, "seen_k_head": seen_k[:64]}
        out_json.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
        result["out_json"] = str(out_json)
        result["out_json_sha256"] = sha256_file(out_json)
        try:
            frun.run.summary.update({"out_ckpt_sha256": ck_sha, "out_ckpt": result["out_ckpt"],
                                     "val_set_sha256": v["val_set_sha256"], "out_json_sha256": result["out_json_sha256"],
                                     "result_label": "in-generator"})
        except Exception as exc:  # noqa: BLE001
            print(f"[tiny] summary string update skipped: {exc}", flush=True)
        frun.log_table("val/pr_curve", result["final_pr"])
        frun.log_artifact_file(out_json, name=f"{task_id}-train-json", artifact_type="training")
        frun.log_artifact_file(ck, name=f"{task_id}-ckpt", artifact_type="model")
        frun.finalize(n_evaluated=v["n_evaluated"], n_manifest=cfg.n_val, metrics=summ, per_image=v["per_image"],
                      allow_nan_keys=nan_keys, log_rich_charts=False)
        print(f"[tiny] done: ckpt {ck} sha {ck_sha[:16]} json {out_json} Forge {frun.run_id} {frun.url}", flush=True)
    return result


# ------------------------------------------------------------------------------------------------ self-test
def _exact_ap(scores: np.ndarray, y: np.ndarray) -> float:
    o = np.argsort(-scores, kind="stable")
    s, yy = scores[o], y[o]
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]       # group ties
    rec, prec = tp[last] / yy.sum(), tp[last] / (tp[last] + fp[last])
    return float((np.diff(np.r_[0.0, rec]) * prec).sum())


def self_test() -> int:
    import torch

    from roadobs.tracking import ForgeRun, collect_provenance

    c: dict[str, Any] = {}
    # 1) histogram AP / FPR95 vs exact on scores that lie on bin edges (ties grouped identically)
    rng = np.random.default_rng(0)
    n = 20000
    y = (rng.random(n) < 0.05).astype(np.int64)
    bins = rng.integers(0, N_HIST, n) + np.where(y == 1, 300, 0)
    bins = np.clip(bins, 0, N_HIST - 1)
    lg = LOGIT_LO + (bins + 0.5) * (LOGIT_HI - LOGIT_LO) / N_HIST
    hp = torch.zeros(N_HIST, dtype=torch.long)
    hn = torch.zeros(N_HIST, dtype=torch.long)
    hist_update(hp, hn, torch.tensor(lg), torch.tensor(y.astype(np.uint8)))
    hm = hist_metrics(hp.numpy(), hn.numpy())
    c["hist_ap_eq_exact"] = abs(hm["AP"] - _exact_ap(lg, y)) < 1e-9
    o = np.argsort(-lg)
    tpr = np.cumsum(y[o]) / y.sum()
    fpr_exact = np.cumsum(1 - y[o]) / (1 - y).sum()
    c["hist_fpr95_close"] = abs(hm["FPR95"] - fpr_exact[np.searchsorted(tpr, 0.95)]) < 2e-3
    void = torch.full((n,), 255, dtype=torch.uint8)
    hp2, hn2 = torch.zeros(N_HIST, dtype=torch.long), torch.zeros(N_HIST, dtype=torch.long)
    hist_update(hp2, hn2, torch.tensor(lg), void)
    c["hist_void_excluded"] = int(hp2.sum() + hn2.sum()) == 0
    perfect = hist_metrics(np.r_[np.zeros(N_HIST - 1), 5], np.r_[7, np.zeros(N_HIST - 1)])
    c["hist_perfect"] = perfect["AP"] == 1.0 and perfect["FPR95"] == 0.0
    # 2) components: 1 hit (50-256), 1 miss (256-1024), 1 FP blob (>= MIN_FP_AREA), 1 speckle (ignored), void FP ignored
    lab = np.zeros((100, 200), np.uint8)
    lab[10:20, 10:20] = 1        # 100 px, hit
    lab[40:60, 40:60] = 1        # 400 px, miss
    lab[90:100, :] = 255
    logit = np.full(lab.shape, -5.0, np.float32)
    logit[10:20, 10:16] = 3.0    # 60 % of the first GT
    logit[45:50, 45:50] = 3.0    # 25 / 400 of the second GT -> miss, but a TP predicted component
    logit[70:75, 150:156] = 3.0  # FP 30 px
    logit[5, 190] = 3.0          # 1 px speckle
    logit[92:99, 100:120] = 3.0  # void -> not counted
    fc = frame_components(logit, lab, 0.0)
    c["comp_hits"] = sorted(fc["gt"]) == [(100, True), (400, False)]
    c["comp_tp_fp"] = (fc["n_tp"], fc["n_fp"]) == (2, 1)
    cm = component_metrics([fc, frame_components(np.full_like(logit, -5.0), np.zeros_like(lab), 0.0)], [2, 0])
    c["comp_bins"] = cm["recall_50_256"] == 1.0 and cm["recall_256_1024"] == 0.0 and math.isnan(cm["recall_1024_4096"])
    c["comp_fp_rates"] = cm["fp_per_frame"] == 0.5 and cm["fp_per_clean_frame"] == 0.0 and cm["n_clean_frames"] == 1
    # 3) loss ignores IGNORE pixels
    tgt = torch.zeros(1, 8, 8, dtype=torch.uint8)
    tgt[0, :2] = 255
    tgt[0, 4, 4] = 1
    a = torch.zeros(1, 1, 8, 8)
    b2 = a.clone()
    b2[0, 0, :2] = 50.0
    c["loss_ignores_255"] = abs(float(loss_fn(a, tgt, 0.5)) - float(loss_fn(b2, tgt, 0.5))) < 1e-6
    # 4) contract-key renaming + summaries
    fc_cfg = forge_config(TrainCfg(), {"seed", "git_sha"}, {"seed": 1, "x": 2})
    c["config_reserved_renamed"] = "cfg_seed" in fc_cfg and "seed" not in fc_cfg and fc_cfg["x"] == 2
    s, nan = to_summary({"a": 1, "b": float("inf"), "c": "str", "d": True}, "p/")
    c["summary_inf_to_nan"] = s.keys() == {"p/a", "p/b"} and nan == ["p/b"] and math.isnan(s["p/b"])
    # 5) data: determinism, role guard, constant-epoch validation set
    cfg = TrainCfg(steps=3, batch=2, crop_h=128, crop_w=256, n_val=3, val_every=2, log_every=1, workers=0, n_panels=2,
                   warmup=1)
    ts = TrainSet(cfg)
    s1, s2 = ts[5], TrainSet(cfg)[5]
    c["train_sample_deterministic"] = bool(torch.equal(s1["rgb"], s2["rgb"]) and torch.equal(s1["target"], s2["target"]))
    c["train_crop_shape"] = tuple(s1["rgb"].shape) == (3, 128, 256) and tuple(s1["target"].shape) == (128, 256)
    c["train_epoch_wraps"] = ts.locate(ts.n_frames + 3)[0] == 1 and ts.locate(3)[0] == 0
    vs = ValSet(cfg)
    d_a = [vs[i]["digest"] for i in range(2)]
    d_b = [ValSet(cfg)[i]["digest"] for i in range(2)]
    from roadobs.train_paste import TrainPasteSampler

    other = TrainPasteSampler("train_val", seed=cfg.val_seed).sample(VAL_EPOCH + 1, 0)
    c["val_set_constant"] = d_a == d_b
    h = hashlib.sha256()
    rgb, tg, lb, meta = other
    for part in (meta["image_id"].encode(), rgb.tobytes(), tg.tobytes(), lb.tobytes()):
        h.update(sha256_bytes(part).encode())
    c["val_digest_epoch_sensitive"] = h.hexdigest() != d_a[0]
    try:
        TrainPasteSampler("train_cal")  # type: ignore[arg-type]
        c["role_train_cal_refused"] = False
    except ValueError:
        c["role_train_cal_refused"] = True
    # 6) full path: train 3 CPU steps + 2 validations + ckpt + JSON + Forge finalize in mode=disabled
    with tempfile.TemporaryDirectory(dir="/var/tmp") as td:
        tdp = Path(td)
        spy: list[dict[str, Any]] = []
        res = train(cfg, mode="disabled", task_id="selftest-tiny", allow_dirty=True, run_dir=tdp / "wandb",
                    ckpt_dir=tdp / "ck", result_dir=tdp / "res", device_name="cpu", verify_tree=False, log_spy=spy)
        keys = set().union(*(set(r) for r in spy))
        need = {"train/loss", "train/lr", "train/grad_norm", "sys/step_ms", "val/loss", "val/AP", "val/FPR95", "val/f1_mean",
                "val/fp_per_frame"}
        c["dense_keys_logged"] = need <= keys
        c["train_steps_logged"] = sorted(r["step"] for r in spy if "train/loss" in r) == [1, 2, 3]
        c["val_steps_logged"] = sorted(r["step"] for r in spy if "val/loss" in r) == [0, 2, 3]
        ck = tdp / "ck" / Path(res["out_ckpt"]).name
        c["ckpt_sha_matches"] = ck.is_file() and sha256_file(ck) == res["out_ckpt_sha256"]
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        from roadobs.tiny_rgb import TinyRGBDetector

        m2 = TinyRGBDetector()
        m2.load_state_dict(sd["state_dict"])
        c["ckpt_loads"] = sd["step"] == 3 and sd["val_set_sha256"] == res["val_set_sha256"]
        rj = json.loads(Path(res["out_json"]).read_text())
        c["json_labels_in_generator"] = rj["result_label"] == "in-generator" and rj["generator_overlap"] is True
        c["json_pins"] = (rj["pins"]["train_splits_sha256"] == "dfc2943760ea01e9d3b444489503fc470e70c2df252ce8522808924c38f7ff90"
                          and rj["pins"]["ood_seg_tree_sha256_pin"].startswith("053003e6"))
        c["val_hash_constant_across_passes"] = len({h_["val_set_sha256"] for h_ in rj["history"]}) == 1 and len(rj["history"]) == 3
        c["seen_k_in_order"] = rj["seen_k_head"] == list(range(6))
        c["final_summary_finite_or_listed"] = all(math.isfinite(x) or k in rj["nan_keys"] for k, x in rj["final_summary"].items())
        c["per_image_rows"] = len(rj["final_per_image"]) == cfg.n_val
        # 7) negative path: an exception inside the live run tags it negative (OOM analogue through ForgeRun.__exit__)
        prov = collect_provenance(manifest_path=None)
        fr = ForgeRun(stage="debug", task_id="selftest-neg", agent="claude", split=SPLIT, prereg_id="PREREG_V2",
                      provenance=prov, mode="disabled", run_dir=tdp / "wandb2")
        try:
            with fr:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (self-test)")
        except torch.cuda.OutOfMemoryError:
            pass
        c["negative_on_exception"] = fr._negative is True
    # 8) dirty-tree guard (simulated): refused without --allow-dirty
    orig = globals()["git_head_clean"]
    globals()["git_head_clean"] = lambda: ("0" * 40, False)
    try:
        train(cfg, mode="disabled", task_id="selftest-dirty", allow_dirty=False, device_name="cpu", verify_tree=False)
        c["dirty_tree_refused"] = False
    except SystemExit:
        c["dirty_tree_refused"] = True
    finally:
        globals()["git_head_clean"] = orig
    # 9) pilot2 anti-domain-shortcut training sample check (determinism + shape + finite)
    cfg_p2 = replace(cfg, cs_obj_prob=0.5, n1_neg_prob=0.5, joint_domain_rand=True)
    ts_p2 = TrainSet(cfg_p2)
    p2a, p2b = ts_p2[4], TrainSet(cfg_p2)[4]
    c["pilot2_domain_rand_deterministic_and_valid"] = (
        bool(torch.equal(p2a["rgb"], p2b["rgb"]) and torch.equal(p2a["target"], p2b["target"]))
        and tuple(p2a["rgb"].shape) == (3, 128, 256)
        and tuple(p2a["target"].shape) == (128, 256)
        and set(torch.unique(p2a["target"]).tolist()).issubset({0, 1, 255})
    )
    good = all(bool(v) for v in c.values())
    print(json.dumps({"v2_tiny_rgb_train_self_test": "PASS" if good else "FAIL", "n_checks": len(c),
                      "n_pass": sum(bool(v) for v in c.values()), **{k: bool(v) for k, v in c.items()}}, indent=1))
    return 0 if good else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--mode", choices=("online", "offline", "disabled"), default="online")
    t.add_argument("--task-id", default=TASK)
    t.add_argument("--agent", default="claude")
    t.add_argument("--allow-dirty", action="store_true", help="self-test / local debugging only")
    for f, fld in TrainCfg.__dataclass_fields__.items():
        typ = fld.type if not isinstance(fld.type, str) else {"int": int, "float": float, "bool": int}[fld.type]
        t.add_argument(f"--{f.replace('_', '-')}", type=typ, default=None)
    sub.add_parser("self-test")
    args = ap.parse_args(argv)
    if args.cmd == "self-test":
        return self_test()
    over = {f: getattr(args, f) for f in TrainCfg.__dataclass_fields__ if getattr(args, f) is not None}
    for bk in ("amp_bf16", "joint_domain_rand"):
        if bk in over:
            over[bk] = bool(over[bk])
    cfg = replace(TrainCfg(), **over)
    train(cfg, mode=args.mode, task_id=args.task_id, allow_dirty=args.allow_dirty, agent=args.agent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
