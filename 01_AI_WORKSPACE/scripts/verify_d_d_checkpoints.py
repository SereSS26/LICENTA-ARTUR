#!/usr/bin/env python3
"""G0-07b — verify UEM D-D checkpoints + pinned DINOv2 torch.hub cache, then
``OoDSegmentationModel.load_from_checkpoint`` on CPU with the network disabled.

CPU only (``CUDA_VISIBLE_DEVICES=""``), never initialises CUDA, writes no
bytecode into ``third_party/`` or the hub cache. Record:
``results/g0/d_d_ckpt_verify.json``. Exit 0 iff every check passes.

Checks (all must pass):
  C1 sha256 of d_d.ckpt / linear-segmentor.ckpt == pinned (== official GitHub
     release ``model-weights`` assets, stream-hashed 2026-12-14).
  C2 restricted (allowlist) unpickling in strict mode for both ckpts and the
     DINOv2 pretrain .pth: no non-allowlisted global referenced.
  C3 DINOv2 hub code dir == git tree of facebookresearch/dinov2@85a24602
     (per-file git blob SHA-1 digest) before AND after model construction;
     pretrain .pth sha256 == pinned.
  C4a official DINOv2 pretrain == linear-segmentor ``backbone.dinov2.*``
     (bit-exact, 176 tensors; d_d's copy is covered by C4b).
  C4b d_d ``segmentor.*`` vs linear-segmentor: all parameters + non-BN buffers
     bit-exact; the only differences are the FPN BatchNorm running stats, which
     drifted during UEM OoD training (Δnum_batches_tracked == d_d global_step).
     The original all-259-tensors-equal hypothesis is recorded (falsified).
  C5 ``load_from_checkpoint(d_d, segmentor_ckpt=linear-segmentor)`` succeeds
     offline (network guard), strict; model.state_dict() == d_d state_dict
     bit-exact (same key set); DINOv2 class loaded from the pinned hub dir;
     no module imported from ~/.cache/torch/hub; CUDA never initialised.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HUB_HOME = os.path.join(WS, "checkpoints", "torch_hub")
os.environ["TORCH_HOME"] = HUB_HOME
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")

import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

sys.path.insert(0, os.path.join(WS, "src"))
from roadobs.ckpt_io import restricted_load, sha256_file, state_dict_summary  # noqa: E402
from roadobs.offline import blocked_attempts, install_network_guard  # noqa: E402

CKPT_DIR = os.path.join(WS, "checkpoints", "d_d")
UEM_DIR = os.path.join(WS, "third_party", "UEM-likelihood-ratio")
HUB_DIR = os.path.join(HUB_HOME, "hub")
DINO_REPO_DIR = os.path.join(HUB_DIR, "facebookresearch_dinov2_main")
DINO_PTH = os.path.join(HUB_DIR, "checkpoints", "dinov2_vitb14_reg4_pretrain.pth")
OUT = os.path.join(WS, "results", "g0", "d_d_ckpt_verify.json")

PINS = {
    "d_d.ckpt": "a50fb82f2207214b3aabb17cc828c2223d851fccbc649adaa49ce747ae04f76d",
    "linear-segmentor.ckpt": "5b2e5fe0019a4037a7ee240e4e05c06d1123064cb6a661c9a30dba642533a401",
    "dinov2_vitb14_reg4_pretrain.pth": "73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71",
}
DINO_COMMIT = "85a24602099d397264d5b30461ad7f3bfd726ca1"  # last dinov2 main commit before UEM weights release (2024-12-31)
DINO_TREE_DIGEST = "8d3edb8a47c96b0d18095b730b731f708f940ae2b985f51884e0e4d6a33a0c9d"  # sha256 of sorted "path\tblobsha1\n"
DINO_TREE_NFILES = 162


def tree_digest(root: str) -> tuple[int, str, list[str]]:
    lines, pycache = [], []
    for dp, dn, fn in os.walk(root):
        if "__pycache__" in dn:
            pycache.append(os.path.relpath(os.path.join(dp, "__pycache__"), root))
        dn[:] = sorted(d for d in dn if d != "__pycache__")
        for f in sorted(fn):
            p = os.path.join(dp, f)
            with open(p, "rb") as fh:
                b = fh.read()
            lines.append(f"{os.path.relpath(p, root)}\t{hashlib.sha1(b'blob %d' % len(b) + b'\0' + b).hexdigest()}\n")
    lines.sort()
    return len(lines), hashlib.sha256("".join(lines).encode()).hexdigest(), pycache


def git(*args: str, cwd: str = WS) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False).stdout.strip()


def sd_equal(a: dict, b: dict) -> tuple[bool, list[str]]:
    import torch

    bad = [k for k in a if k not in b or a[k].dtype != b[k].dtype or a[k].shape != b[k].shape or not torch.equal(a[k], b[k])]
    bad += [f"+{k}" for k in b if k not in a]
    return not bad, bad[:20]


def main() -> int:
    t0 = time.time()
    rec: dict = {
        "task": "G0-07b",
        "script": os.path.relpath(__file__, WS),
        "script_sha256": sha256_file(__file__),
        "ckpt_io_sha256": sha256_file(os.path.join(WS, "src", "roadobs", "ckpt_io.py")),
        "offline_sha256": sha256_file(os.path.join(WS, "src", "roadobs", "offline.py")),
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", ".")),
        "uem_commit": git("rev-parse", "HEAD", cwd=UEM_DIR),
        "torch_home": HUB_HOME,
        "dinov2_commit": DINO_COMMIT,
        "checks": {},
    }
    checks = rec["checks"]

    # C1 + C2: hashes + strict restricted unpickling
    ckpts = {}
    for name in ("d_d.ckpt", "linear-segmentor.ckpt"):
        ck, rep = restricted_load(os.path.join(CKPT_DIR, name), PINS[name], mode="strict")
        ckpts[name] = ck
        rec[f"ckpt::{name}"] = {
            **rep,
            "pl_version": ck.get("pytorch-lightning_version"),
            "epoch": ck.get("epoch"),
            "global_step": ck.get("global_step"),
            "hparams_name": ck.get("hparams_name"),
            "state_dict": state_dict_summary(ck["state_dict"]),
        }
    checks["C1_ckpt_sha256"] = True  # restricted_load raises on mismatch
    checks["C2_ckpt_restricted_unpickle"] = True  # strict mode raises on non-allowlisted global

    # C3: pinned hub cache
    n, dig, pyc = tree_digest(DINO_REPO_DIR)
    rec["dinov2_tree_before"] = {"n_files": n, "digest": dig, "pycache_dirs": pyc}
    pre_ok = n == DINO_TREE_NFILES and dig == DINO_TREE_DIGEST
    dino_sd, dino_rep = restricted_load(DINO_PTH, PINS["dinov2_vitb14_reg4_pretrain.pth"], mode="strict")
    rec["dinov2_pretrain"] = {**dino_rep, "state_dict": state_dict_summary(dino_sd)}

    # C4: frozen-backbone bit-exact consistency
    dd_sd, seg_sd = ckpts["d_d.ckpt"]["state_dict"], ckpts["linear-segmentor.ckpt"]["state_dict"]
    seg_dino = {k[len("backbone.dinov2."):]: v for k, v in seg_sd.items() if k.startswith("backbone.dinov2.")}
    dd_seg = {k[len("segmentor."):]: v for k, v in dd_sd.items() if k.startswith("segmentor.")}
    c4: dict = {}
    c4["pretrain_eq_segmentor_dinov2"], c4["pretrain_eq_segmentor_dinov2_bad"] = sd_equal(dino_sd, seg_dino)
    c4["n_dinov2_tensors"] = len(dino_sd)
    c4["n_segmentor_tensors"] = len(seg_sd)
    # Original (iter #4, pre-run) hypothesis: d_d segmentor.* == linear-segmentor, all 259 tensors.
    # FALSIFIED on first run: the 8 FPN BatchNorm layers kept updating running stats during the
    # 1500-step UEM OoD training (segmentor params had requires_grad=False but BN stayed in train
    # mode). Kept here, reported, NOT a gate. Re-specified gate (post-observation, flagged for
    # review): every nn.Parameter + every non-BN buffer bit-exact; the differing set is exactly the
    # BN running stats; Δnum_batches_tracked == d_d global_step (mechanism confirmation).
    orig_ok, _ = sd_equal(seg_sd, dd_seg)
    c4["orig_hypothesis_all_259_bitexact"] = orig_ok
    import torch

    bn_suffix = ("running_mean", "running_var", "num_batches_tracked")
    diff = sorted(k for k in seg_sd if not torch.equal(seg_sd[k], dd_seg[k]))
    nbt = sorted({(int(seg_sd[k]), int(dd_seg[k])) for k in diff if k.endswith("num_batches_tracked")})
    dd_step = int(ckpts["d_d.ckpt"]["global_step"])
    n_bn_layers = sum(k.endswith("num_batches_tracked") for k in seg_sd)
    c4["segmentor_diff_keys"] = diff
    c4["segmentor_diff_only_bn_running_stats"] = bool(diff) and all(k.endswith(bn_suffix) for k in diff)
    c4["segmentor_diff_covers_all_bn_layers"] = len(diff) == 3 * n_bn_layers
    c4["bn_num_batches_tracked_seg_vs_dd"] = nbt
    c4["bn_delta_eq_dd_global_step"] = len(nbt) == 1 and nbt[0][1] - nbt[0][0] == dd_step
    c4["bn_running_mean_rel_l2"] = {
        k: float((seg_sd[k] - dd_seg[k]).norm() / seg_sd[k].norm()) for k in diff if k.endswith("running_mean")
    }
    c4["segmentor_params_and_nonbn_bitexact"], _ = sd_equal(
        {k: v for k, v in seg_sd.items() if k not in diff}, {k: dd_seg[k] for k in seg_sd if k not in diff}
    )
    rec["C4_detail"] = c4
    checks["C4a_dinov2_pretrain_eq_ckpt_backbone_bitexact"] = c4["pretrain_eq_segmentor_dinov2"]
    checks["C4b_segmentor_params_bitexact_bn_drift_explained"] = bool(
        c4["segmentor_params_and_nonbn_bitexact"]
        and c4["segmentor_diff_only_bn_running_stats"]
        and c4["segmentor_diff_covers_all_bn_layers"]
        and c4["bn_delta_eq_dd_global_step"]
    )
    del dino_sd, seg_dino

    # C5: offline load_from_checkpoint on CPU
    install_network_guard()
    import torch

    torch.hub.set_dir(HUB_DIR)
    assert torch.hub.get_dir() == HUB_DIR
    sys.path.insert(0, UEM_DIR)
    c5: dict = {"torch": torch.__version__}
    try:
        from modeling.ood_segmentation import OoDSegmentationModel

        tl = time.time()
        model = OoDSegmentationModel.load_from_checkpoint(
            os.path.join(CKPT_DIR, "d_d.ckpt"),
            segmentor_ckpt=os.path.join(CKPT_DIR, "linear-segmentor.ckpt"),
            map_location="cpu",
        )
        c5["load_seconds"] = round(time.time() - tl, 2)
        model.eval()
        msd = model.state_dict()
        c5["state_dict_eq_d_d"], c5["state_dict_bad"] = sd_equal(dd_sd, msd)
        dino_cls = type(model.segmentor.backbone.dinov2)
        import inspect

        dino_file = os.path.realpath(inspect.getfile(dino_cls))
        c5["dinov2_class"] = f"{dino_cls.__module__}.{dino_cls.__qualname__}"
        c5["dinov2_class_file"] = dino_file
        c5["dinov2_from_pinned_hub"] = dino_file.startswith(os.path.realpath(DINO_REPO_DIR) + os.sep)
        user_hub = os.path.realpath(os.path.expanduser("~/.cache/torch/hub"))
        c5["modules_from_user_hub_cache"] = sorted(
            m for m, mod in list(sys.modules.items()) if (getattr(mod, "__file__", None) or "").startswith(user_hub)
        )
        c5["n_params"] = sum(p.numel() for p in model.parameters())
        c5["n_trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        c5["device"] = str(next(model.parameters()).device)
        c5["dinov2_n_register_tokens"] = int(getattr(model.segmentor.backbone.dinov2, "num_register_tokens", -1))
        c5["dinov2_patch_size"] = int(model.segmentor.backbone.dinov2.patch_size)
        c5["eval_mode"] = model.hparams.SOLVER.EVAL_MODE
        c5["eval_window"] = list(model.hparams.SOLVER.EVAL_WINDOW_SIZE)
        c5["eval_stride"] = list(model.hparams.SOLVER.EVAL_STRIDE)
        c5["load_ok"] = True
    except Exception as e:  # recorded, check fails
        c5["load_ok"] = False
        c5["error"] = f"{type(e).__name__}: {e}"[:2000]
        c5["traceback"] = traceback.format_exc()[-4000:]
    c5["network_attempts_blocked"] = blocked_attempts()
    c5["cuda_initialized"] = bool(torch.cuda.is_initialized())
    rec["C5_detail"] = c5
    checks["C5_load_from_checkpoint_offline_cpu"] = bool(
        c5.get("load_ok")
        and c5.get("state_dict_eq_d_d")
        and c5.get("dinov2_from_pinned_hub")
        and not c5.get("modules_from_user_hub_cache")
        and not c5["cuda_initialized"]
    )

    n2, dig2, pyc2 = tree_digest(DINO_REPO_DIR)
    rec["dinov2_tree_after"] = {"n_files": n2, "digest": dig2, "pycache_dirs": pyc2}
    checks["C3_dinov2_hub_pinned"] = bool(
        pre_ok and n2 == DINO_TREE_NFILES and dig2 == DINO_TREE_DIGEST and not pyc and not pyc2
    )
    rec["third_party_uem_status"] = git("status", "--porcelain", "--ignored", cwd=UEM_DIR)
    checks["C0_third_party_untouched"] = rec["third_party_uem_status"] == ""

    rec["all_ok"] = all(checks.values())
    rec["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(rec, f, indent=2, sort_keys=False, default=str)
    print(json.dumps({"checks": checks, "all_ok": rec["all_ok"], "seconds": rec["seconds"], "out": OUT}, indent=1))
    return 0 if rec["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
