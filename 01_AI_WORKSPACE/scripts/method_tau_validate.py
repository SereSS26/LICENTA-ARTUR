#!/usr/bin/env python3
"""METHOD / H-tau1b (amends H-tau1): does ``tau_hat`` from the hole-filled road mask predict real objects' pixel scale?

Hypothesis **H-tau1** (one hypothesis, one commit; ``src/roadobs/method/tau.py``): on a flat road the pixel height of
an object standing at bottom row ``v_b`` is ``h_px = H_obj * (v_b - v_h) / H_cam``. If the per-frame horizon
``v_h_hat`` fitted to the width of the hole-filled road mask is right, ``log h_px - log hpx_hat(v_b)`` is constant per
object class up to the object-height spread and annotation noise. The estimator whose residual spread is smallest
predicts object scale best, which is what ``tau(v; z)`` must do for the calibration ``g(s, tau)`` and the VoI selector.

Data (DEV-synth split, PREREG §0: unlimited iterations; DEV-real / SELECT / HOLDOUT are NOT read):

* frames = the 484 DEV-synth v1 base frames (Cityscapes val with road), listed by the manifest candidate
  ``results/g2/d2a/dev_synth_v1.manifest_candidate.json`` (sha pinned);
* road mask = Cityscapes GT ``labelId == 7`` (**oracle road**; the segmentor-predicted road is the next step);
* objects = Cityscapes ``instanceIds`` of ``person`` (24) and ``car`` (26), extracted from the local gtFine zip
  (``manifests/local_archives.json``) into ``data/Cityscapes_instanceIds`` (a separate root, so the pinned DEV-synth
  ``data/Cityscapes/gtFine`` tree hash is untouched). Integrity: ``instanceIds`` must reproduce ``labelIds`` exactly.

Instance eligibility (identical for every estimator, fixed before any data is read): class in {person, car},
instance id >= 1000 (no group/crowd regions), bbox not touching any frame border, bbox height ``>= MIN_H_PX = 16``.
``h_px`` = bbox height, ``v_b`` = bbox bottom row. Residual ``r = log h_px - log max(hpx_hat(v_b), 1)`` with the
deployed 1-px floor (no estimator-dependent drops; floored instances are counted).

Statistic: ``sigma_e`` = 1.4826 * weighted MAD of the residuals after subtracting the per-class weighted median
(pooled over both classes). Paired bootstrap over frames (2000 replicates, seed 0) for the ratios; bootstrap over
``seq_id`` blocks reported as sensitivity only.

**Pre-declared decision rule (written before the data is read):**

* D-tau1a. Road-mask candidate = ``horizon``, unless ``sigma_horizon / sigma_width`` has CI95 lower bound > 1
  (``width`` significantly better), then ``width``. Tie-break toward ``horizon``: it does not assume a constant road
  width, which is false across scenes.
* D-tau1b. ADOPT the road-mask candidate as the method's ``tau_hat`` iff ``sigma_cand / sigma_row <= 0.90`` AND the
  CI95 upper bound of that ratio is < 1. Otherwise ``tau_hat = row`` (r = v/H) and the road-mask estimator becomes an
  ablation.
* Reference only (no decision): ``sigma_horizon / sigma_fixed_horizon`` with ``v_h0`` = median per-frame ``v_h_hat``
  (in-sample constant). If its CI95 lower bound is > 1 (per-frame worse than one constant), the follow-up hypothesis
  is H-tau2: a label-free per-sequence / per-dataset median of the per-frame horizon.
* Frames where the fit is not ``ok`` use declared in-sample fallbacks (median ``v_h_hat`` / median slope over ok
  frames); their count is reported.

Also checked (must hold exactly, ASSERTED since H-tau1b; NaN-aware ``RoadGeometry.same_as``): hole invariance. The fit
on the DEV-synth road WITH the pasted-obstacle holes (``labelRaw == 1``) equals the fit on road + obstacles
(``labelRaw in {1, 2}``) and the fit on Cityscapes ``labelId == 7``, on all 484 frames, at every margin below.

H-tau1 result (git ``81ecac6``, Forge ``vrzabjii``): ``KEEP_ROW`` (decisive ratio ``width/row = 1.18 [1.12, 1.26]``),
verdict kept as recorded. Diagnosed AFTER that run: Cityscapes GT marks columns 0-5 and W-6..W-1 ``out of roi``, so
the margin-0 truncation test never fired and the saturated bottom rows flattened the width line.

**Amendment H-tau1b (committed before this run; written after seeing the H-tau1 failure, hence a DEV iteration under
PREREG §0, NOT a confirmation):** the only change to the estimator is ``tau.TRUNC_MARGIN_PX = 8``: a row is
truncated when its span reaches within 8 px of a side border (8 >= the documented 5-6 px band). Same data, same
eligibility, same statistic, same rule D-tau1a/b, same bootstrap (seed 0). Informative only, no decision: the whole
analysis at margins 0 / 16 (margin 0 must reproduce H-tau1's sigmas bit-for-bit; it is a regression check). The
in-sample constant horizon 380 explored after H-tau1 (sigma 0.425, computed on the target objects themselves) is NOT
used anywhere and is not an argument for adoption.

**Pre-declared chain (audit iter #16 §4; fixed now, before any H-tau1b number is seen), all on margin 8:**

1. H-tau1b: rule D-tau1a/b above. ``ADOPT_<cand>`` -> step 3. ``KEEP_ROW`` -> step 2.
2. H-tau2 ``camera_horizon`` (label-free: road masks only, no object labels): ``hpx_hat(v) = C_H (v - v_h0)`` with
   ``v_h0`` = median of the per-frame ``v_h_hat`` over the frames whose fit is ok, pooled over one camera (the
   DEV-synth base frames are one camera rig; deployed = running median over a drive of the same camera).
   Rule D-tau2: ADOPT iff ``sigma_cam / sigma_row <= 0.90`` AND CI95 upper bound < 1, paired frame bootstrap
   (2000, seed 0) in which ``v_h0`` is RE-ESTIMATED in every replicate (lower weighted median over the resampled ok
   frames), so the CI includes the constant's own estimation error. ADOPT -> step 3. Else STOP: ``tau_hat = row``
   is final, the road-mask estimators stay ablations, and no further tau variant is tried on these 484 frames.
3. Any ADOPT is PROVISIONAL. It must be reconfirmed, with the frozen code and the same rule and no amendment, on the
   segmentor-PREDICTED road mask (UEM ``argmax sem_seg == road``) of the same frames (H-tau1c, confirmatory).
   If H-tau1c does not adopt, ``tau_hat = row``.

H-tau1b result (git ``8676be8``, Forge ``n8kwznzq``, JSON sha ``371a2e06...``): ``ADOPT_HORIZON`` (``horizon/row =
0.674 [0.607, 0.761]``), status ``PROVISIONAL_PENDING_H-tau1c_PREDICTED_ROAD``.

**H-tau1c (confirmatory; ``run --road predicted``; this section committed before any H-tau1c number is computed):**

* Road mask = the UEM D-D segmentor's own prediction ``argmax sem_seg == road`` (Cityscapes trainId 0) on the
  DEV-synth v1 image (pasted obstacles included, i.e. the deployed input), captured at ``z = 1`` exhaustive by
  ``scripts/g2_d1_oracle_resolution.py --save-road-mask-dir`` in the 2 shards ``devsynth-z1-full`` (queue jobs
  ``...gemini-...-shard0`` git ``4edc0b1`` / ``...153313Z-claude-...-shard1`` git ``8ad696d``, both worker-clean, same
  ``plan_sha256 f1723fde...``; the only diff between the two worker commits is a planning .md). 1-bit PNGs in
  ``data/DEV_synth/v1_pred_road_z1/``. Integrity, all asserted: both shard record files sha-pinned; record
  ``image_id`` set == the 484 manifest ids; every mask's sha256 == its record's ``pred_road_mask_sha256`` and its
  pixel count == ``pred_road_px``; mask tree sha pinned; shape ``(1024, 2048)`` bool.
* Frozen: ``src/roadobs/method/tau.py`` sha must equal the H-tau1b one (``f4437be8...``, asserted), margin 8, same
  objects / eligibility (GT ``instanceIds``; the road source is the only change), same statistic, same fallbacks,
  same bootstrap (2000, seed 0), same rule ``decide()`` = D-tau1a/b. The oracle analysis is recomputed in the same
  run and must reproduce the H-tau1b sigmas and verdict bit-for-bit (regression, asserted); the GT hole invariance
  stays asserted on 484/484.
* Rule D-tau1c: H-tau1c CONFIRMS iff ``decide()`` on the predicted road returns the H-tau1b verdict
  (``ADOPT_HORIZON``) -> ``tau_hat = horizon`` is final for the METHOD phase. Anything else (``KEEP_ROW``, or a
  switch of the D-tau1a candidate to ``ADOPT_WIDTH``, which would be a different estimator selected on the
  confirmation data) -> ``tau_hat = row`` is final and the road-mask estimators are ablations. No H-tau2 fallback
  (chain step 3); H-tau2 on the predicted road is reported as information only.
* Information only, no decision: margins 0 / 16 on the predicted road; per-frame ``|v_h(pred) - v_h(GT)|`` on frames
  ok under both; IoU of the predicted road with the visible GT road (``labelRaw == 1``); the 1-px floored fraction
  per estimator (H-tau1b limitation: 703/7523 horizon residuals floored).

Sub-commands: ``extract-instance-ids`` | ``self-test`` | ``run [--mode ...] [--road oracle|predicted]``.
CPU only, no model, no GPU, nothing but small JSON written (``results/method/tau/``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))

from roadobs.method import tau as T  # noqa: E402

HYP = "H-tau1b"
PRIMARY_MARGIN = T.TRUNC_MARGIN_PX     # 8, decides
SENS_MARGINS = (0, 16)                 # informative only; 0 == H-tau1
H_TAU1_JSON = WS / "results/method/tau/H-tau1-validation.json"
H_TAU1_JSON_SHA256 = "f5b531dc0992e5b3186423ca58a98518386a52cc4b9c0e3fd599f4be7deaedff"
MANIFEST = WS / "results/g2/d2a/dev_synth_v1.manifest_candidate.json"
# Re-pinned after Gemini's rebuild (verifier fix df1adc5): the file differs from the H-tau1 pin 6829ae07... ONLY in
# its single ``generator_sha256`` field (319a049a... vs 10ecfe27...); substituting the old value back gives 6829ae07...
# exactly, and the labelRaw tree (f468049f...) is unchanged.
MANIFEST_SHA256 = "303122aa2b560448020a0c6acf555b24912ca65d77f8b663146765ea6d77ccba"
CS_ROOT = WS / "data/Cityscapes"
CS_GT_LABELIDS_TREE_SHA256 = "1b5901f2960ac4c2803a578452fc0213b8ad27ec45f488202b0e8004a95dd67b"
DS_ROOT = WS / "data/DEV_synth/v1"
DS_LABELRAW_TREE_SHA256 = "f468049f787ea81ec9277e150413d5ec1126994697417e9564d9fd174e1ed541"
INST_ZIP = Path("/home/ai/Downloads/archive(2).zip")
INST_ROOT = WS / "data/Cityscapes_instanceIds"
INST_RE = re.compile(r"^gtFine/val/([a-z]+)/(\1_\d{6}_\d{6})_gtFine_instanceIds\.png$")
INST_TREE_SHA256: str | None = "3415b07953a54642b96ce397d5ad39d65e0803227de747fdf3e1039c4f53c6c7"  # 500 files
N_CS_VAL = 500
N_FRAMES = 484
H, W = 1024, 2048
ROAD_LABEL_ID = 7
CLASSES = {24: "person", 26: "car"}
MIN_H_PX = 16
N_BOOT = 2000
SEED = 0
RATIO_MAX = 0.90
MAD_K = 1.4826
OUT_DIR = WS / "results/method/tau"
EST = T.ESTIMATORS                     # ("horizon", "width", "row", "fixed_horizon")
# H-tau1c (predicted road), all pinned before the run
HYP_C = "H-tau1c"
H_TAU1B_JSON = WS / "results/method/tau/H-tau1b-validation.json"
H_TAU1B_JSON_SHA256 = "371a2e0621d9094d89f660002c0492dccbf6514b62466f11d997a9c03e733036"
TAU_MODULE_SHA256_FROZEN = "f4437be842ef3ab504a06bda0dc7f245964627f9752aa87ce1071acb74556e94"   # == H-tau1b
PRED_PARENT, PRED_SUB = WS / "data/DEV_synth", "v1_pred_road_z1"
PRED_TREE_SHA256 = "fc360d0780e9e0e4aa67f117015914f5a54884fb4f34bd592d03533831f7f2e4"   # 484 files
PRED_SHARDS = {
    "results/g2/d2a/devsynth-z1-full/shard-00of02.json.gz":
        "68eb2e01350256423556286b819d0b13714a172bf54b4528bea57cb152a0015f",
    "results/g2/d2a/devsynth-z1-full/shard-01of02.json.gz":
        "e0b8e7b28fe147780df683b3c41b708d3e0a5e5d65f5960096442ec8c55dbd5b",
}
PRED_PLAN_SHA256 = "f1723fde"          # prefix, both shards
DS_ROAD_RAW = 1                        # labelRaw: 0 void/other, 1 road (visible), 2 pasted obstacle


# ------------------------------------------------------------------------------------------------ hashing
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def tree_sha256(parent: Path, sub: str) -> tuple[str, int]:
    """Same convention as ``scripts/g2_devsynth_build.py::tree_sha256`` (sorted ``sha256sum`` lines, recursive)."""
    root = parent / sub
    rels = sorted(str(p.relative_to(parent)) for p in root.rglob("*") if p.is_file())
    h = hashlib.sha256()
    for r in rels:
        h.update(f"{sha256_file(parent / r)}  {r}\n".encode())
    return h.hexdigest(), len(rels)


def git_state() -> tuple[str, bool]:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=WS, capture_output=True, text=True, check=True).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=WS, capture_output=True, text=True,
                           check=True).stdout.strip() != ""
    return sha.strip(), dirty


# ------------------------------------------------------------------------------------------------ extract
def cmd_extract_instance_ids(_args: argparse.Namespace) -> int:
    """Extract only the 500 strict-pattern val instanceIds members (no traversal possible; zipfile checks CRC-32)."""
    t0 = time.time()
    with zipfile.ZipFile(INST_ZIP) as zf:
        names = sorted(n for n in zf.namelist() if INST_RE.match(n))
        if len(names) != N_CS_VAL:
            raise SystemExit(f"{INST_ZIP}: {len(names)} val instanceIds members, expected {N_CS_VAL}")
        for n in names:
            dst = INST_ROOT / n
            if dst.exists():
                raise SystemExit(f"refusing to overwrite {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(n) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)
    t, n = tree_sha256(INST_ROOT, "gtFine")
    print(json.dumps({"what": "Cityscapes val gtFine instanceIds (H-tau1 object heights)", "zip": str(INST_ZIP),
                      "zip_size": INST_ZIP.stat().st_size, "n_files": n, "tree_sha256": t,
                      "per_city": dict(Counter(INST_RE.match(x).group(1) for x in names)),  # type: ignore[union-attr]
                      "seconds": round(time.time() - t0, 1)}, indent=1))
    return 0


# ------------------------------------------------------------------------------------------------ per frame
def _read(path: Path, dtype: Any) -> np.ndarray:
    import cv2

    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None or a.shape != (H, W) or a.dtype != dtype:
        raise RuntimeError(f"{path}: unexpected {None if a is None else (a.shape, a.dtype)}")
    return a


def load_pred_road(path: Path, sha256: str, n_px: int | None = None) -> np.ndarray:
    """The segmentor's 1-bit road PNG (written by ``PIL.Image.fromarray(bool).save``) -> bool (H, W), integrity-checked."""
    from PIL import Image

    if sha256_file(path) != sha256:
        raise RuntimeError(f"{path}: predicted road mask sha256 mismatch vs its record")
    with Image.open(path) as im:
        if im.mode != "1":
            raise RuntimeError(f"{path}: PNG mode {im.mode!r}, expected '1'")
        a = np.asarray(im)
    if a.shape != (H, W) or a.dtype != np.bool_:
        raise RuntimeError(f"{path}: unexpected {(a.shape, a.dtype)}")
    if n_px is not None and int(a.sum()) != n_px:
        raise RuntimeError(f"{path}: {int(a.sum())} road px != record {n_px}")
    return a


def process_frame(item: dict[str, Any]) -> dict[str, Any]:
    """Geometry fits (3 road variants) + eligible instances for one DEV-synth base frame. Pure function of files.

    If ``item`` carries ``pred_road_mask`` (H-tau1c), the segmentor-predicted road is fitted too (``geom_pred_*``);
    the GT fits and the hole-invariance check are computed exactly as before.
    """
    base_label = WS / item["base_label"]
    label = WS / item["label"]
    if sha256_file(base_label) != item["base_label_sha256"] or sha256_file(label) != item["label_sha256"]:
        raise RuntimeError(f"{item['image_id']}: label sha256 mismatch vs manifest candidate")
    cs_id = Path(item["base_label"]).name[: -len("_gtFine_labelIds.png")]
    city = cs_id.split("_")[0]
    lab = _read(base_label, np.uint8)
    raw = _read(label, np.uint8)
    inst = _read(INST_ROOT / "gtFine/val" / city / f"{cs_id}_gtFine_instanceIds.png", np.uint16).astype(np.int32)

    lab_from_inst = np.where(inst >= 1000, inst // 1000, inst)
    inst_consistent = bool(np.array_equal(lab_from_inst, lab))

    road_cs = lab == ROAD_LABEL_ID
    road_holes = raw == 1
    road_full = (raw == 1) | (raw == 2)
    geoms, hole_inv = {}, {}
    for mg in (PRIMARY_MARGIN, *SENS_MARGINS):
        g = T.fit_road_geometry(road_cs, trunc_margin=mg)
        g_holes = T.fit_road_geometry(road_holes, trunc_margin=mg)
        g_full = T.fit_road_geometry(road_full, trunc_margin=mg)
        geoms[mg] = g.as_dict()
        hole_inv[mg] = bool(g.same_as(g_holes) and g.same_as(g_full))

    from scipy import ndimage

    insts = []
    ids = np.unique(inst[inst >= 1000])
    ids = ids[np.isin(ids // 1000, list(CLASSES))]
    if ids.size:
        objs = ndimage.find_objects(np.where(np.isin(inst, ids), inst, 0), max_label=int(ids.max()))
        area = np.bincount(inst.ravel(), minlength=int(ids.max()) + 1)
        for iid in ids.tolist():
            sl = objs[iid - 1]
            v0, v1, x0, x1 = sl[0].start, sl[0].stop - 1, sl[1].start, sl[1].stop - 1
            border = v0 == 0 or x0 == 0 or v1 == H - 1 or x1 == W - 1
            hpx = v1 - v0 + 1
            insts.append({"inst_id": int(iid), "cls": CLASSES[iid // 1000], "v_top": int(v0), "v_b": int(v1),
                          "h_px": int(hpx), "w_px": int(x1 - x0 + 1), "area": int(area[iid]),
                          "border": bool(border), "eligible": bool(not border and hpx >= MIN_H_PX)})
    out = {"image_id": item["image_id"], "cs_id": cs_id, "seq_id": item["seq_id"], "city": city,
           "geom": geoms[PRIMARY_MARGIN], "geom_by_margin": geoms, "hole_invariant": hole_inv[PRIMARY_MARGIN],
           "hole_invariant_by_margin": hole_inv, "inst_consistent": inst_consistent,
           "n_road_px": int(road_cs.sum()), "instances": insts}
    if "pred_road_mask" in item:
        pred = load_pred_road(WS / item["pred_road_mask"], item["pred_road_mask_sha256"], item["pred_road_px"])
        vis = raw == DS_ROAD_RAW
        inter, union = int((pred & vis).sum()), int((pred | vis).sum())
        out |= {"geom_pred_by_margin": {mg: T.fit_road_geometry(pred, trunc_margin=mg).as_dict()
                                        for mg in (PRIMARY_MARGIN, *SENS_MARGINS)},
                "pred_road_px": int(pred.sum()), "pred_iou_visible_gt_road": inter / union if union else float("nan")}
    return out


# ------------------------------------------------------------------------------------------------ statistics
def wmedian(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Lower weighted median along the last axis (``x`` (..., N), ``w`` (N,) >= 0, sum > 0)."""
    order = np.argsort(x, axis=-1, kind="stable")
    xs = np.take_along_axis(x, order, axis=-1)
    cw = np.cumsum(w[order], axis=-1)
    k = (cw < 0.5 * cw[..., -1:]).sum(axis=-1)
    return np.take_along_axis(xs, k[..., None], axis=-1)[..., 0]


def robust_sigma(res: np.ndarray, cls: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """``res`` (E, N). Per-class weighted median offsets, then pooled 1.4826*wMAD. Returns (sigma (E,), offsets)."""
    centred = np.empty_like(res)
    offs = {}
    for c in sorted(set(cls.tolist())):
        m = cls == c
        offs[c] = wmedian(res[:, m], w[m])
        centred[:, m] = res[:, m] - offs[c][:, None]
    keep = w > 0
    return MAD_K * wmedian(np.abs(centred[:, keep]), w[keep]), offs


def per_class_sigma(res: np.ndarray, cls: np.ndarray) -> dict[str, list[float]]:
    out = {}
    for c in sorted(set(cls.tolist())):
        m = cls == c
        s, _ = robust_sigma(res[:, m], cls[m], np.ones(int(m.sum())))
        out[c] = s.tolist()
    return out


def bootstrap(res: np.ndarray, cls: np.ndarray, unit: np.ndarray, n_units: int, n_boot: int, seed: int
              ) -> np.ndarray:
    """Paired bootstrap over units (frames or sequences): sigma (n_boot, E)."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, res.shape[0]))
    for b in range(n_boot):
        cnt = rng.multinomial(n_units, np.full(n_units, 1.0 / n_units))
        w = cnt[unit].astype(np.float64)
        out[b], _ = robust_sigma(res, cls, w)
    return out


def ci95(x: np.ndarray) -> list[float]:
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def decide(point: dict[str, float], ci: dict[str, list[float]]) -> dict[str, Any]:
    """The pre-declared D-tau1a / D-tau1b rule (module docstring)."""
    cand = "width" if ci["horizon/width"][0] > 1.0 else "horizon"
    key = f"{cand}/row"
    adopt = point[key] <= RATIO_MAX and ci[key][1] < 1.0
    ref = "PER_FRAME_WORSE_THAN_CONSTANT" if ci["horizon/fixed_horizon"][0] > 1.0 else (
        "PER_FRAME_BETTER_THAN_CONSTANT" if ci["horizon/fixed_horizon"][1] < 1.0 else "PER_FRAME_EQ_CONSTANT")
    return {"candidate": cand, "adopt_road_mask_tau": bool(adopt), "tau_hat": cand if adopt else "row",
            "verdict": f"ADOPT_{cand.upper()}" if adopt else "KEEP_ROW", "reference_vs_constant": ref,
            "rule": f"cand=width iff CI95_lo(horizon/width)>1 else horizon; adopt iff ratio(cand/row)<={RATIO_MAX} "
                    "and CI95_hi<1 (frame bootstrap)"}


def residuals(frames: list[dict[str, Any]], fb: dict[str, float]) -> dict[str, Any]:
    rows, res, n_floor = [], [], Counter()
    for fi, fr in enumerate(frames):
        g = T.RoadGeometry(**fr["geom"])
        for o in fr["instances"]:
            if not o["eligible"]:
                continue
            r = []
            for e in EST:
                hp = float(T.hpx_at(e, float(o["v_b"]), g, v_h_fallback=fb["v_h"], slope_fallback=fb["slope"],
                                    v_h0=fb["v_h"]))
                if hp < T.HPX_FLOOR:
                    n_floor[e] += 1
                r.append(math.log(o["h_px"]) - math.log(max(hp, T.HPX_FLOOR)))
            res.append(r)
            rows.append({"frame": fi, "image_id": fr["image_id"], "seq_id": fr["seq_id"], "cls": o["cls"],
                         "inst_id": o["inst_id"], "v_b": o["v_b"], "h_px": o["h_px"], "area": o["area"],
                         "geom_ok": g.ok, **{f"res_{e}": x for e, x in zip(EST, r)}})
    return {"rows": rows, "res": np.asarray(res, dtype=np.float64).T, "n_floored": {e: n_floor[e] for e in EST}}


def analyse(frames: list[dict[str, Any]], n_boot: int = N_BOOT) -> dict[str, Any]:
    ok = [fr for fr in frames if fr["geom"]["ok"]]
    if not ok:
        raise RuntimeError("no frame has an ok road geometry")
    fb = {"v_h": float(np.median([fr["geom"]["v_h"] for fr in ok])),
          "slope": float(np.median([fr["geom"]["slope"] for fr in ok]))}
    rr = residuals(frames, fb)
    res = rr["res"]
    cls = np.array([r["cls"] for r in rr["rows"]])
    unit_f = np.array([r["frame"] for r in rr["rows"]])
    seqs = sorted({fr["seq_id"] for fr in frames})
    sidx = {s: i for i, s in enumerate(seqs)}
    unit_s = np.array([sidx[r["seq_id"]] for r in rr["rows"]])
    sig, offs = robust_sigma(res, cls, np.ones(res.shape[1]))
    pairs = [("horizon", "row"), ("width", "row"), ("horizon", "width"), ("horizon", "fixed_horizon"),
             ("fixed_horizon", "row")]
    ix = {e: i for i, e in enumerate(EST)}
    point = {f"{a}/{b}": float(sig[ix[a]] / sig[ix[b]]) for a, b in pairs}
    bf = bootstrap(res, cls, unit_f, len(frames), n_boot, SEED)
    bs = bootstrap(res, cls, unit_s, len(seqs), n_boot, SEED)
    ci_f = {f"{a}/{b}": ci95(bf[:, ix[a]] / bf[:, ix[b]]) for a, b in pairs}
    ci_s = {f"{a}/{b}": ci95(bs[:, ix[a]] / bs[:, ix[b]]) for a, b in pairs}
    # physical sanity: implied object height (m) if H_cam = H_CAM_M: h_px / (v_b - v_h) * H_CAM_M
    implied = {c: float(math.exp(offs[c][ix["horizon"]]) * T.H_REF_M) for c in offs}
    from scipy.stats import spearmanr

    spear = {}
    for c in sorted(set(cls.tolist())):
        m = cls == c
        lh = np.log([r["h_px"] for r, k in zip(rr["rows"], m) if k])
        spear[c] = {e: float(spearmanr(lh, lh - res[ix[e], m]).statistic) for e in EST}
    vh = np.array([fr["geom"]["v_h"] for fr in ok])
    return {
        "n_frames": len(frames), "n_frames_geom_ok": len(ok),
        "geom_fail_reasons": dict(Counter(fr["geom"]["reason"] for fr in frames if not fr["geom"]["ok"])),
        "fallback_in_sample": fb,
        "v_h_quantiles": {q: float(np.quantile(vh, float(q))) for q in ("0.0", "0.05", "0.25", "0.5", "0.75", "0.95",
                                                                        "1.0")},
        "v_h_median_by_city": {c: float(np.median([fr["geom"]["v_h"] for fr in ok if fr["city"] == c]))
                               for c in sorted({fr["city"] for fr in ok})},
        "slope_quantiles": {q: float(np.quantile([fr["geom"]["slope"] for fr in ok], float(q)))
                            for q in ("0.05", "0.5", "0.95")},
        "n_rows_fit_quantiles": {q: float(np.quantile([fr["geom"]["n_rows_fit"] for fr in ok], float(q)))
                                 for q in ("0.0", "0.05", "0.5")},
        "n_instances": {"eligible": int(res.shape[1]), **{c: int((cls == c).sum()) for c in sorted(set(cls))},
                        "all_person_car": sum(len(fr["instances"]) for fr in frames),
                        "border": sum(o["border"] for fr in frames for o in fr["instances"]),
                        "too_small": sum((not o["border"]) and o["h_px"] < MIN_H_PX
                                         for fr in frames for o in fr["instances"])},
        "n_floored": rr["n_floored"],
        "sigma": {e: float(sig[ix[e]]) for e in EST},
        "sigma_per_class": {c: dict(zip(EST, v)) for c, v in per_class_sigma(res, cls).items()},
        "implied_height_m_horizon": implied,
        "spearman_logh_vs_loghpx": spear,
        "ratio_point": point, "ratio_ci95_frame_boot": ci_f, "ratio_ci95_seq_block_boot": ci_s,
        "n_seq": len(seqs), "n_boot": n_boot, "seed": SEED,
        "decision": decide(point, ci_f),
        "rows": rr["rows"],
    }


def h_tau2(frames: list[dict[str, Any]], rows: list[dict[str, Any]], n_boot: int = N_BOOT) -> dict[str, Any]:
    """Pre-declared H-tau2 ``camera_horizon`` (rule D-tau2, module docstring), ``v_h0`` re-estimated per replicate.

    ``rows`` = ``analyse(frames)["rows"]`` (eligible instances, same order). Point ``v_h0`` = ``np.median`` of the
    ok per-frame ``v_h_hat`` (identical to the ``fixed_horizon`` reference, checked); replicates use the lower
    weighted median over the resampled ok frames.
    """
    n = len(frames)
    ok = np.array([fr["geom"]["ok"] for fr in frames])
    vh = np.array([fr["geom"]["v_h"] for fr in frames], dtype=np.float64)
    fidx = np.array([r["frame"] for r in rows])
    vb = np.array([r["v_b"] for r in rows], dtype=np.float64)
    lh = np.log(np.array([r["h_px"] for r in rows], dtype=np.float64))
    cls = np.array([r["cls"] for r in rows])

    def res_cam(v_h0: float) -> np.ndarray:
        return lh - np.log(np.maximum(T.C_H * (vb - v_h0), T.HPX_FLOOR))

    res_row = lh - np.log(np.maximum(T.C_H * vb, T.HPX_FLOOR))
    v_h0 = float(np.median(vh[ok]))
    rc = res_cam(v_h0)
    consistent = bool(np.allclose(rc, [r["res_fixed_horizon"] for r in rows], rtol=0, atol=1e-12)
                      and np.allclose(res_row, [r["res_row"] for r in rows], rtol=0, atol=1e-12))
    sig, _ = robust_sigma(np.stack([rc, res_row]), cls, np.ones(lh.size))
    point = float(sig[0] / sig[1])
    seqs = sorted({fr["seq_id"] for fr in frames})
    sidx = {s: i for i, s in enumerate(seqs)}
    out: dict[str, Any] = {"v_h0": v_h0, "n_frames_ok": int(ok.sum()), "sigma_camera_horizon": float(sig[0]),
                           "sigma_row": float(sig[1]), "ratio_point": point, "consistent_with_fixed_horizon": consistent}
    for name, frame_unit, n_units in (("frame", np.arange(n), n),
                                      ("seq_block", np.array([sidx[fr["seq_id"]] for fr in frames]), len(seqs))):
        rng = np.random.default_rng(SEED)
        ratio = np.empty(n_boot)
        v0s = np.empty(n_boot)
        for b in range(n_boot):
            cnt = rng.multinomial(n_units, np.full(n_units, 1.0 / n_units))
            wf = cnt[frame_unit].astype(np.float64)
            v0s[b] = float(wmedian(vh[ok][None, :], wf[ok])[0])
            s, _ = robust_sigma(np.stack([res_cam(v0s[b]), res_row]), cls, wf[fidx])
            ratio[b] = s[0] / s[1]
        out[f"ratio_ci95_{name}_boot"] = ci95(ratio)
        out[f"v_h0_ci95_{name}_boot"] = ci95(v0s)
    lo, hi = out["ratio_ci95_frame_boot"]
    adopt = point <= RATIO_MAX and hi < 1.0
    out |= {"adopt": bool(adopt), "verdict": "ADOPT_CAMERA_HORIZON" if adopt else "KEEP_ROW",
            "rule": f"adopt iff ratio(camera_horizon/row)<={RATIO_MAX} and CI95_hi<1 (frame bootstrap, v_h0 "
                    "re-estimated per replicate)"}
    return out


def chain_verdict(dec_1b: dict[str, Any], h2: dict[str, Any]) -> dict[str, Any]:
    """Pre-declared chain H-tau1b -> H-tau2 -> stop (module docstring). Every ADOPT is provisional (H-tau1c)."""
    if dec_1b["adopt_road_mask_tau"]:
        return {"H-tau1b": dec_1b["verdict"], "H-tau2": "NOT_REACHED", "tau_hat": dec_1b["tau_hat"],
                "status": "PROVISIONAL_PENDING_H-tau1c_PREDICTED_ROAD"}
    if h2["adopt"]:
        return {"H-tau1b": dec_1b["verdict"], "H-tau2": h2["verdict"], "tau_hat": "camera_horizon",
                "status": "PROVISIONAL_PENDING_H-tau1c_PREDICTED_ROAD"}
    return {"H-tau1b": dec_1b["verdict"], "H-tau2": h2["verdict"], "tau_hat": "row",
            "status": "FINAL_STOP_ROW (no further tau variants on the 484 DEV-synth base frames)"}


def with_margin(frames: list[dict[str, Any]], mg: int) -> list[dict[str, Any]]:
    return [{**fr, "geom": fr["geom_by_margin"][mg], "hole_invariant": fr["hole_invariant_by_margin"][mg]}
            for fr in frames]


def with_pred(frames: list[dict[str, Any]], mg: int) -> list[dict[str, Any]]:
    """Same frames / instances, geometry from the segmentor-predicted road at margin ``mg`` (H-tau1c)."""
    return [{**fr, "geom": fr["geom_pred_by_margin"][mg]} for fr in frames]


def decide_h1c(dec_pred: dict[str, Any], verdict_h1b: str) -> dict[str, Any]:
    """Pre-declared rule D-tau1c (module docstring): confirm iff ``decide()`` on the predicted road == H-tau1b."""
    if not verdict_h1b.startswith("ADOPT_"):
        raise ValueError(f"H-tau1c is only reached after an H-tau1b ADOPT, got {verdict_h1b!r}")
    confirmed = bool(dec_pred["adopt_road_mask_tau"] and dec_pred["verdict"] == verdict_h1b)
    return {"H-tau1b": verdict_h1b, "H-tau1c": dec_pred["verdict"], "confirmed": confirmed,
            "tau_hat": dec_pred["tau_hat"] if confirmed else "row",
            "status": "FINAL_CONFIRMED_ON_PREDICTED_ROAD" if confirmed else
                      "FINAL_ROW (H-tau1c did not reconfirm H-tau1b; road-mask estimators are ablations)",
            "rule": "confirm iff decide(predicted road) == H-tau1b verdict; else tau_hat=row; no H-tau2 fallback"}


# ------------------------------------------------------------------------------------------------ self-test
def _synthetic_frames(rng: np.random.Generator, n: int, vh_sd: float) -> list[dict[str, Any]]:
    """Frames whose objects obey the flat-road law around a per-frame horizon; geometry from a synthetic road."""
    frames = []
    for f in range(n):
        vh = 420.0 + rng.normal(0, vh_sd)
        a = rng.uniform(2.0, 4.0)
        g = T.fit_road_geometry(T._trapezoid(H, W, vh, a, 1024.0 + rng.uniform(-100, 100)))
        insts = []
        for k in range(8):
            c = "car" if k % 2 else "person"
            hobj = (1.5 if c == "car" else 1.7) * math.exp(rng.normal(0, 0.08))
            vb = int(rng.uniform(vh + 20, 1000))
            hpx = max(MIN_H_PX, int(round(hobj * (vb - vh) / T.H_CAM_M)))
            insts.append({"inst_id": 1000 + k, "cls": c, "v_top": vb - hpx + 1, "v_b": vb, "h_px": hpx, "w_px": 10,
                          "area": 100, "border": False, "eligible": True})
        frames.append({"image_id": f"syn{f}", "cs_id": f"syn{f}", "seq_id": f"s{f // 4}", "city": "syn",
                       "geom": g.as_dict(), "hole_invariant": True, "inst_consistent": True, "n_road_px": 1,
                       "instances": insts})
    return frames


def cmd_self_test(_args: argparse.Namespace) -> int:
    checks: dict[str, bool] = {}
    st = T.self_test()
    checks["tau_module_self_test"] = st["ok"]
    x = np.array([[3.0, 1.0, 2.0, 10.0]])
    checks["wmedian_unit"] = float(wmedian(x, np.ones(4))[0]) == 2.0          # lower median
    checks["wmedian_weights"] = float(wmedian(x, np.array([0.0, 0.0, 1.0, 5.0]))[0]) == 10.0
    checks["wmedian_zero_weight_ignored"] = float(wmedian(x, np.array([1.0, 0.0, 1.0, 1.0]))[0]) == 3.0
    rng = np.random.default_rng(123)
    fr = _synthetic_frames(rng, 120, vh_sd=25.0)
    a1 = analyse(fr, n_boot=200)
    a2 = analyse(fr, n_boot=200)
    checks["deterministic"] = json.dumps({k: v for k, v in a1.items() if k != "rows"}, sort_keys=True) == \
        json.dumps({k: v for k, v in a2.items() if k != "rows"}, sort_keys=True)
    checks["law_frames_adopt_horizon"] = a1["decision"]["verdict"] == "ADOPT_HORIZON"
    checks["law_frames_beat_constant"] = a1["decision"]["reference_vs_constant"] == "PER_FRAME_BETTER_THAN_CONSTANT"
    checks["implied_heights"] = abs(a1["implied_height_m_horizon"]["car"] - 1.5) < 0.1 and \
        abs(a1["implied_height_m_horizon"]["person"] - 1.7) < 0.1
    # negative control: object heights independent of geometry -> no estimator may be adopted
    neg = _synthetic_frames(np.random.default_rng(7), 120, vh_sd=25.0)
    rng2 = np.random.default_rng(8)
    for f in neg:
        for o in f["instances"]:
            o["h_px"] = int(rng2.integers(MIN_H_PX, 300))
    a3 = analyse(neg, n_boot=200)
    checks["negative_control_keeps_row"] = a3["decision"]["verdict"] == "KEEP_ROW"
    # constant horizon: per-frame estimate cannot beat the constant
    fr4 = _synthetic_frames(np.random.default_rng(9), 120, vh_sd=0.0)
    a4 = analyse(fr4, n_boot=200)
    checks["constant_horizon_not_better"] = a4["decision"]["reference_vs_constant"] != "PER_FRAME_BETTER_THAN_CONSTANT"
    # H-tau2 / chain: a constant-horizon camera must adopt camera_horizon; the negative control must stop at row
    h4 = h_tau2(fr4, a4["rows"], n_boot=200)
    checks["h2_consistent_with_fixed_horizon"] = h4["consistent_with_fixed_horizon"]
    checks["h2_constant_camera_adopts"] = h4["verdict"] == "ADOPT_CAMERA_HORIZON"
    h3 = h_tau2(neg, a3["rows"], n_boot=200)
    checks["h2_negative_control_keeps_row"] = h3["verdict"] == "KEEP_ROW"
    checks["chain_stop"] = chain_verdict(a3["decision"], h3)["tau_hat"] == "row"
    checks["chain_h1b_adopt_skips_h2"] = chain_verdict(a1["decision"], h3)["H-tau2"] == "NOT_REACHED"
    checks["chain_h2_adopt"] = chain_verdict({"adopt_road_mask_tau": False, "verdict": "KEEP_ROW"}, h4)[
        "tau_hat"] == "camera_horizon"
    # margin plumbing: with_margin swaps geometry + invariance flag
    mf = [{**f, "geom_by_margin": {0: {"x": 0}, 8: f["geom"]}, "hole_invariant_by_margin": {0: False, 8: True}}
          for f in fr4[:2]]
    checks["with_margin"] = with_margin(mf, 0)[0]["geom"] == {"x": 0} and with_margin(mf, 8)[1]["hole_invariant"]
    # H-tau1c: rule D-tau1c + predicted-mask plumbing / integrity
    adopt_h = {"adopt_road_mask_tau": True, "verdict": "ADOPT_HORIZON", "tau_hat": "horizon"}
    adopt_w = {"adopt_road_mask_tau": True, "verdict": "ADOPT_WIDTH", "tau_hat": "width"}
    keep = {"adopt_road_mask_tau": False, "verdict": "KEEP_ROW", "tau_hat": "row"}
    checks["h1c_confirm"] = decide_h1c(adopt_h, "ADOPT_HORIZON")["tau_hat"] == "horizon" and \
        decide_h1c(adopt_h, "ADOPT_HORIZON")["confirmed"]
    checks["h1c_keep_row"] = decide_h1c(keep, "ADOPT_HORIZON")["tau_hat"] == "row"
    checks["h1c_candidate_switch_is_row"] = decide_h1c(adopt_w, "ADOPT_HORIZON")["tau_hat"] == "row" and \
        not decide_h1c(adopt_w, "ADOPT_HORIZON")["confirmed"]
    try:
        decide_h1c(adopt_h, "KEEP_ROW")
        checks["h1c_unreachable_after_keep_row"] = False
    except ValueError:
        checks["h1c_unreachable_after_keep_row"] = True
    pf = [{**f, "geom_pred_by_margin": {8: {"p": 8}, 0: {"p": 0}}} for f in fr4[:2]]
    checks["with_pred"] = with_pred(pf, 8)[0]["geom"] == {"p": 8} and with_pred(pf, 0)[1]["geom"] == {"p": 0} and \
        with_pred(pf, 8)[0]["instances"] is fr4[0]["instances"]
    import tempfile

    from PIL import Image

    mask = T._trapezoid(H, W, 400.0, 3.0, 1024.0)
    mask[700:760, 900:980] = False                                    # an obstacle hole
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "x_road_pred.png"
        Image.fromarray(mask).save(mp, format="PNG")                  # exactly as the GPU worker writes it
        sm = sha256_file(mp)
        checks["pred_mask_roundtrip"] = bool(np.array_equal(load_pred_road(mp, sm, int(mask.sum())), mask))
        for bad_kw in ({"sha256": "0" * 64}, {"n_px": int(mask.sum()) + 1}):
            try:
                load_pred_road(mp, **({"sha256": sm} | bad_kw))
                checks[f"pred_mask_rejects_{next(iter(bad_kw))}"] = False
            except RuntimeError:
                checks[f"pred_mask_rejects_{next(iter(bad_kw))}"] = True
    ok = all(checks.values())
    print(json.dumps({"ok": ok, "n_pass": sum(checks.values()), "n_checks": len(checks), "checks": checks,
                      "tau_module": {"n_pass": st["n_pass"], "n_checks": st["n_checks"]},
                      "synthetic_point": a1["ratio_point"], "negative_point": a3["ratio_point"]}, indent=1))
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ run
def cmd_run(args: argparse.Namespace) -> int:
    t0 = time.time()
    sha, dirty = git_state()
    if dirty and args.mode != "disabled":
        raise SystemExit("refusing a logged run from a dirty tree (commit first)")
    if INST_TREE_SHA256 is None:
        raise SystemExit("instanceIds tree sha not pinned")
    if sha256_file(MANIFEST) != MANIFEST_SHA256:
        raise SystemExit("manifest candidate sha256 mismatch")
    pins = {"cityscapes_gtFine_labelIds_val": (tree_sha256(CS_ROOT, "gtFine"), CS_GT_LABELIDS_TREE_SHA256),
            "dev_synth_v1_labelRaw": (tree_sha256(DS_ROOT, "labelRaw"), DS_LABELRAW_TREE_SHA256),
            "cityscapes_instanceIds_val": (tree_sha256(INST_ROOT, "gtFine"), INST_TREE_SHA256)}
    bad = {k: v[0][0] for k, v in pins.items() if v[0][0] != v[1]}
    if bad:
        raise SystemExit(f"input tree pins mismatch: {bad}")
    items = json.loads(MANIFEST.read_text())["items"]
    if len(items) != N_FRAMES:
        raise SystemExit(f"{len(items)} manifest items != {N_FRAMES}")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        frames = list(ex.map(process_frame, items, chunksize=4))
    n_hole = sum(fr["hole_invariant"] for fr in frames)
    n_cons = sum(fr["inst_consistent"] for fr in frames)
    if n_cons != len(frames):
        raise SystemExit(f"instanceIds inconsistent with labelIds on {len(frames) - n_cons} frames")
    hole_by_margin = {mg: sum(fr["hole_invariant_by_margin"][mg] for fr in frames)
                      for mg in (PRIMARY_MARGIN, *SENS_MARGINS)}
    if any(v != len(frames) for v in hole_by_margin.values()):   # audit iter #16 §3: asserted, NaN-aware
        raise SystemExit(f"hole invariance violated (frames invariant per margin: {hole_by_margin})")
    res = analyse(frames)
    h2 = h_tau2(frames, res["rows"])
    if not h2["consistent_with_fixed_horizon"]:
        raise SystemExit("H-tau2 vectorised residuals disagree with the fixed_horizon reference")
    chain = chain_verdict(res["decision"], h2)
    sens = {}
    for mg in SENS_MARGINS:
        a = analyse(with_margin(frames, mg))
        sens[mg] = {k: a[k] for k in ("n_frames_geom_ok", "geom_fail_reasons", "sigma", "ratio_point",
                                      "ratio_ci95_frame_boot", "v_h_quantiles", "implied_height_m_horizon",
                                      "decision")}
        sens[mg]["n_rows_truncated_quantiles"] = {
            q: float(np.quantile([fr["geom_by_margin"][mg]["n_rows_truncated"] for fr in frames], float(q)))
            for q in ("0.05", "0.5", "0.95")}
    # margin 0 == H-tau1 regression (bit-for-bit on the sigmas), if the H-tau1 result is present and intact
    regress: dict[str, Any] = {"available": H_TAU1_JSON.exists()}
    if regress["available"]:
        if sha256_file(H_TAU1_JSON) != H_TAU1_JSON_SHA256:
            raise SystemExit("H-tau1 result sha256 mismatch")
        old = json.loads(H_TAU1_JSON.read_text())
        regress |= {"sigma_equal": old["sigma"] == sens[0]["sigma"],
                    "verdict_equal": old["decision"]["verdict"] == sens[0]["decision"]["verdict"]}
        if not (regress["sigma_equal"] and regress["verdict_equal"]):
            raise SystemExit(f"margin 0 does not reproduce H-tau1: {regress}")
    st_ok = T.self_test()["ok"]
    out = {"what": f"METHOD {HYP}: tau_hat from the hole-filled road mask vs object pixel scale (oracle GT road), "
                   f"truncation margin {PRIMARY_MARGIN} px + pre-declared chain H-tau1b -> H-tau2 -> stop",
           "script": "scripts/method_tau_validate.py", "script_sha256": sha256_file(Path(__file__)),
           "tau_module_sha256": sha256_file(WS / "src/roadobs/method/tau.py"), "git_sha": sha, "git_dirty": dirty,
           "env": {"python": platform.python_version(), "numpy": np.__version__,
                   "scipy": __import__("scipy").__version__},
           "constants": {"C_H": T.C_H, "C_W": T.C_W, "H_REF_M": T.H_REF_M, "H_CAM_M": T.H_CAM_M,
                         "W_REF_M": T.W_REF_M, "KEEP_FRAC": T.KEEP_FRAC, "MIN_ROWS": T.MIN_ROWS,
                         "HPX_FLOOR": T.HPX_FLOOR, "MIN_H_PX": MIN_H_PX, "RATIO_MAX": RATIO_MAX,
                         "TRUNC_MARGIN_PX": PRIMARY_MARGIN, "SENS_MARGINS": list(SENS_MARGINS),
                         "classes": CLASSES, "road_label_id": ROAD_LABEL_ID},
           "inputs": {"manifest_candidate": str(MANIFEST.relative_to(WS)), "manifest_sha256": MANIFEST_SHA256,
                      **{k: v[1] for k, v in pins.items()}},
           "hole_invariant_frames": n_hole, "hole_invariant_frames_by_margin": hole_by_margin,
           "inst_consistent_frames": n_cons, "tau_self_test_ok": st_ok,
           **{k: v for k, v in res.items() if k != "rows"},
           "h_tau2": h2, "chain": chain, "sensitivity_by_margin_informative": sens, "margin0_regression_h_tau1": regress,
           "per_frame": [{k: fr[k] for k in ("image_id", "seq_id", "geom", "hole_invariant")} |
                         {"v_h_by_margin": {mg: g["v_h"] for mg, g in fr["geom_by_margin"].items()}}
                         for fr in frames],
           "seconds": round(time.time() - t0, 1)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{HYP}-validation.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    brief = {k: out[k] for k in ("n_frames", "n_frames_geom_ok", "geom_fail_reasons", "hole_invariant_frames_by_margin",
                                 "n_instances", "n_floored", "sigma", "ratio_point", "ratio_ci95_frame_boot",
                                 "implied_height_m_horizon", "v_h_quantiles", "decision", "h_tau2", "chain",
                                 "margin0_regression_h_tau1", "seconds")}
    brief["sensitivity_by_margin_informative"] = {mg: {k: v[k] for k in ("n_frames_geom_ok", "sigma", "ratio_point",
                                                                         "decision")} for mg, v in sens.items()}
    brief |= {"out": str(out_path.relative_to(WS)), "sha256": sha256_file(out_path)}
    print(json.dumps(brief, indent=1), flush=True)
    if args.mode == "disabled":
        return 0

    from roadobs.tracking import ForgeRun, collect_provenance

    prov = collect_provenance(manifest_path=MANIFEST)
    metrics: dict[str, Any] = {"n_frames_geom_ok": out["n_frames_geom_ok"], "hole_invariant_frames": n_hole,
                               "n_instances_eligible": out["n_instances"]["eligible"],
                               "tau_self_test_ok": float(st_ok), "adopt_road_mask_tau": float(
                                   out["decision"]["adopt_road_mask_tau"]), "seconds": out["seconds"]}
    metrics |= {f"sigma_{e}": v for e, v in out["sigma"].items()}
    metrics |= {f"ratio_{k.replace('/', '_over_')}": v for k, v in out["ratio_point"].items()}
    for k, (lo, hi) in out["ratio_ci95_frame_boot"].items():
        kk = k.replace("/", "_over_")
        metrics[f"ratio_{kk}_ci95_lo"], metrics[f"ratio_{kk}_ci95_hi"] = lo, hi
    metrics |= {f"v_h_q{q}": v for q, v in out["v_h_quantiles"].items()}
    metrics |= {f"implied_height_m_{c}": v for c, v in out["implied_height_m_horizon"].items()}
    metrics |= {"h2_v_h0": h2["v_h0"], "h2_sigma_camera_horizon": h2["sigma_camera_horizon"],
                "h2_ratio_camera_horizon_over_row": h2["ratio_point"],
                "h2_ratio_ci95_lo": h2["ratio_ci95_frame_boot"][0], "h2_ratio_ci95_hi": h2["ratio_ci95_frame_boot"][1],
                "h2_adopt": float(h2["adopt"]), "trunc_margin_px": float(PRIMARY_MARGIN)}
    for mg, v in sens.items():
        metrics |= {f"sens_m{mg}_sigma_{e}": x for e, x in v["sigma"].items()}
        metrics[f"sens_m{mg}_n_frames_geom_ok"] = v["n_frames_geom_ok"]
    per_image = [{"image_id": fr["image_id"], "seq_id": fr["seq_id"], "geom_ok": fr["geom"]["ok"],
                  "reason": fr["geom"]["reason"], "v_h": fr["geom"]["v_h"], "slope": fr["geom"]["slope"],
                  "n_rows_fit": fr["geom"]["n_rows_fit"], "hole_invariant": fr["hole_invariant"],
                  "n_eligible": sum(o["eligible"] for o in fr["instances"])} for fr in frames]
    with ForgeRun(stage="debug", task_id=f"METHOD-{HYP}-validate", agent=args.agent, split="DEV-synth-v1-base",
                  prereg_id="METHOD", provenance=prov, mode=args.mode,
                  tags=("method:tau", f"hyp:{HYP}", "road:gt-oracle", f"verdict:{out['decision']['verdict']}",
                        f"h2:{h2['verdict']}", f"tau_hat:{chain['tau_hat']}"),
                  config={"hypothesis": HYP, "kind": "estimator-validation", "script_sha256": out["script_sha256"],
                          "trunc_margin_px": PRIMARY_MARGIN, "chain": chain,
                          "tau_module_sha256": out["tau_module_sha256"], "n_boot": N_BOOT, "bootstrap_seed": SEED,
                          "estimators": list(EST), "rule": out["decision"]["rule"],
                          "verdict": out["decision"]["verdict"]}) as run:
        run.log_artifact_file(out_path, name=f"METHOD-{HYP}-validation", artifact_type="diagnostic")
        run.finalize(n_evaluated=len(frames), n_manifest=len(items), metrics=metrics, per_image=per_image,
                     per_component=res["rows"], allow_nan_keys=[k for k, v in metrics.items()
                                                                if isinstance(v, float) and math.isnan(v)])
        print(f"[{HYP}] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
    return 0


def _pred_items(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach each manifest item's predicted-road record (path, sha, px); every pin asserted."""
    import gzip

    recs: dict[str, dict[str, Any]] = {}
    shard_meta = []
    for rel, sha in PRED_SHARDS.items():
        p = WS / rel
        if sha256_file(p) != sha:
            raise SystemExit(f"{rel}: shard sha256 mismatch")
        d = json.loads(gzip.decompress(p.read_bytes()))
        if d["manifest_sha256"] != MANIFEST_SHA256 or not d["plan_sha256"].startswith(PRED_PLAN_SHA256) or \
                d["z"] != 1.0 or d["mode"] != "exhaustive" or d["worker_git_dirty"]:
            raise SystemExit(f"{rel}: shard header does not match the pinned z=1 exhaustive plan")
        shard_meta.append({"file": rel, "sha256": sha, "worker_git_sha": d["worker_git_sha"],
                           "worker_queue_job": d["worker_queue_job"], "n_records": len(d["records"])})
        for r in d["records"]:
            if r["image_id"] in recs:
                raise SystemExit(f"{r['image_id']}: duplicated across shards")
            recs[r["image_id"]] = {k: r[k] for k in ("pred_road_mask", "pred_road_mask_sha256", "pred_road_px")}
    if set(recs) != {it["image_id"] for it in items}:
        raise SystemExit("predicted-road records do not cover exactly the manifest image ids")
    tree = tree_sha256(PRED_PARENT, PRED_SUB)
    if tree != (PRED_TREE_SHA256, N_FRAMES):
        raise SystemExit(f"predicted road mask tree mismatch: {tree}")
    return [{**it, **recs[it["image_id"]]} for it in items], {"shards": shard_meta, "mask_tree_sha256": tree[0]}


def cmd_run_predicted(args: argparse.Namespace) -> int:
    """H-tau1c: frozen code + rule D-tau1a/b on the segmentor-predicted road, rule D-tau1c (module docstring)."""
    t0 = time.time()
    sha, dirty = git_state()
    if dirty and args.mode != "disabled":
        raise SystemExit("refusing a logged run from a dirty tree (commit first)")
    tau_sha = sha256_file(WS / "src/roadobs/method/tau.py")
    if tau_sha != TAU_MODULE_SHA256_FROZEN:
        raise SystemExit("tau.py differs from the H-tau1b version (frozen code required)")
    if sha256_file(H_TAU1B_JSON) != H_TAU1B_JSON_SHA256:
        raise SystemExit("H-tau1b result sha256 mismatch")
    h1b = json.loads(H_TAU1B_JSON.read_text())
    if sha256_file(MANIFEST) != MANIFEST_SHA256:
        raise SystemExit("manifest candidate sha256 mismatch")
    pins = {"cityscapes_gtFine_labelIds_val": (tree_sha256(CS_ROOT, "gtFine"), CS_GT_LABELIDS_TREE_SHA256),
            "dev_synth_v1_labelRaw": (tree_sha256(DS_ROOT, "labelRaw"), DS_LABELRAW_TREE_SHA256),
            "cityscapes_instanceIds_val": (tree_sha256(INST_ROOT, "gtFine"), INST_TREE_SHA256)}
    bad = {k: v[0][0] for k, v in pins.items() if v[0][0] != v[1]}
    if bad:
        raise SystemExit(f"input tree pins mismatch: {bad}")
    items0 = json.loads(MANIFEST.read_text())["items"]
    if len(items0) != N_FRAMES:
        raise SystemExit(f"{len(items0)} manifest items != {N_FRAMES}")
    items, pred_prov = _pred_items(items0)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        frames = list(ex.map(process_frame, items, chunksize=4))
    n_cons = sum(fr["inst_consistent"] for fr in frames)
    if n_cons != len(frames):
        raise SystemExit(f"instanceIds inconsistent with labelIds on {len(frames) - n_cons} frames")
    hole_by_margin = {mg: sum(fr["hole_invariant_by_margin"][mg] for fr in frames)
                      for mg in (PRIMARY_MARGIN, *SENS_MARGINS)}
    if any(v != len(frames) for v in hole_by_margin.values()):
        raise SystemExit(f"GT hole invariance violated (frames invariant per margin: {hole_by_margin})")
    # regression: the oracle analysis must reproduce H-tau1b bit-for-bit
    res_or = analyse(frames)
    regress = {"sigma_equal": res_or["sigma"] == h1b["sigma"],
               "verdict_equal": res_or["decision"]["verdict"] == h1b["decision"]["verdict"],
               "ratio_point_equal": res_or["ratio_point"] == h1b["ratio_point"]}
    if not all(regress.values()):
        raise SystemExit(f"oracle path does not reproduce H-tau1b: {regress}")
    # the confirmatory analysis
    fp = with_pred(frames, PRIMARY_MARGIN)
    res = analyse(fp)
    h1c = decide_h1c(res["decision"], h1b["decision"]["verdict"])
    h2 = h_tau2(fp, res["rows"])           # information only (no fallback, chain step 3)
    if not h2["consistent_with_fixed_horizon"]:
        raise SystemExit("H-tau2 vectorised residuals disagree with the fixed_horizon reference")
    sens = {}
    for mg in SENS_MARGINS:
        a = analyse(with_pred(frames, mg))
        sens[mg] = {k: a[k] for k in ("n_frames_geom_ok", "geom_fail_reasons", "sigma", "ratio_point",
                                      "ratio_ci95_frame_boot", "v_h_quantiles", "implied_height_m_horizon",
                                      "decision", "n_floored")}
    both = [(fr["geom_pred_by_margin"][PRIMARY_MARGIN]["v_h"], fr["geom"]["v_h"]) for fr in frames
            if fr["geom_pred_by_margin"][PRIMARY_MARGIN]["ok"] and fr["geom"]["ok"]]
    dvh = np.abs(np.array([a - b for a, b in both]))
    iou = np.array([fr["pred_iou_visible_gt_road"] for fr in frames])
    qs = ("0.05", "0.25", "0.5", "0.75", "0.95")
    n_el = res["n_instances"]["eligible"]
    info = {"v_h_abs_diff_pred_vs_gt": {"n_frames_both_ok": len(both),
                                        **{q: float(np.quantile(dvh, float(q))) for q in qs},
                                        "frac_le_10px": float((dvh <= 10).mean()),
                                        "frac_le_25px": float((dvh <= 25).mean())},
            "pred_iou_visible_gt_road": {q: float(np.nanquantile(iou, float(q))) for q in qs},
            "floored_frac": {e: res["n_floored"][e] / n_el for e in EST},
            "floored_frac_oracle_h_tau1b": {e: res_or["n_floored"][e] / n_el for e in EST},
            "same_eligible_instances_as_oracle": res_or["n_instances"] == res["n_instances"]}
    if not info["same_eligible_instances_as_oracle"]:
        raise SystemExit("eligible instance set differs between oracle and predicted analyses")
    out = {"what": f"METHOD {HYP_C}: confirmatory tau_hat on the UEM-predicted road (argmax sem_seg == road, z=1), "
                   f"frozen tau.py + rule D-tau1a/b, margin {PRIMARY_MARGIN}; rule D-tau1c",
           "script": "scripts/method_tau_validate.py", "script_sha256": sha256_file(Path(__file__)),
           "tau_module_sha256": tau_sha, "git_sha": sha, "git_dirty": dirty,
           "env": {"python": platform.python_version(), "numpy": np.__version__,
                   "scipy": __import__("scipy").__version__},
           "constants": {"HPX_FLOOR": T.HPX_FLOOR, "MIN_H_PX": MIN_H_PX, "RATIO_MAX": RATIO_MAX,
                         "TRUNC_MARGIN_PX": PRIMARY_MARGIN, "SENS_MARGINS": list(SENS_MARGINS), "classes": CLASSES},
           "inputs": {"manifest_candidate": str(MANIFEST.relative_to(WS)), "manifest_sha256": MANIFEST_SHA256,
                      **{k: v[1] for k, v in pins.items()}, "predicted_road": pred_prov,
                      "h_tau1b_json_sha256": H_TAU1B_JSON_SHA256},
           "hole_invariant_frames_by_margin_gt": hole_by_margin, "inst_consistent_frames": n_cons,
           "oracle_regression_h_tau1b": regress, "tau_self_test_ok": T.self_test()["ok"],
           **{k: v for k, v in res.items() if k != "rows"},
           "h_tau1c": h1c, "h_tau2_informative": h2, "sensitivity_by_margin_informative": sens,
           "informative": info,
           "per_frame": [{"image_id": fr["image_id"], "seq_id": fr["seq_id"],
                          "geom_pred": fr["geom_pred_by_margin"][PRIMARY_MARGIN], "v_h_gt": fr["geom"]["v_h"],
                          "pred_road_px": fr["pred_road_px"], "pred_iou_visible_gt_road": fr["pred_iou_visible_gt_road"]}
                         for fr in frames],
           "seconds": round(time.time() - t0, 1)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{HYP_C}-validation.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    brief = {k: out[k] for k in ("n_frames", "n_frames_geom_ok", "geom_fail_reasons", "n_instances", "n_floored",
                                 "sigma", "ratio_point", "ratio_ci95_frame_boot", "ratio_ci95_seq_block_boot",
                                 "implied_height_m_horizon", "v_h_quantiles", "decision", "h_tau1c",
                                 "oracle_regression_h_tau1b", "informative", "seconds")}
    brief["h_tau2_informative"] = {k: h2[k] for k in ("v_h0", "ratio_point", "ratio_ci95_frame_boot", "verdict")}
    brief["sensitivity_by_margin_informative"] = {mg: {k: v[k] for k in ("n_frames_geom_ok", "sigma", "ratio_point",
                                                                         "decision")} for mg, v in sens.items()}
    brief |= {"out": str(out_path.relative_to(WS)), "sha256": sha256_file(out_path)}
    print(json.dumps(brief, indent=1), flush=True)
    if args.mode == "disabled":
        return 0

    from roadobs.tracking import ForgeRun, collect_provenance

    prov = collect_provenance(manifest_path=MANIFEST)
    metrics: dict[str, Any] = {"n_frames_geom_ok": out["n_frames_geom_ok"],
                               "n_instances_eligible": n_el, "tau_self_test_ok": float(out["tau_self_test_ok"]),
                               "adopt_road_mask_tau": float(out["decision"]["adopt_road_mask_tau"]),
                               "h1c_confirmed": float(h1c["confirmed"]), "seconds": out["seconds"],
                               "trunc_margin_px": float(PRIMARY_MARGIN)}
    metrics |= {f"sigma_{e}": v for e, v in out["sigma"].items()}
    metrics |= {f"ratio_{k.replace('/', '_over_')}": v for k, v in out["ratio_point"].items()}
    for k, (lo, hi) in out["ratio_ci95_frame_boot"].items():
        kk = k.replace("/", "_over_")
        metrics[f"ratio_{kk}_ci95_lo"], metrics[f"ratio_{kk}_ci95_hi"] = lo, hi
    metrics |= {f"v_h_q{q}": v for q, v in out["v_h_quantiles"].items()}
    metrics |= {f"implied_height_m_{c}": v for c, v in out["implied_height_m_horizon"].items()}
    metrics |= {f"floored_frac_{e}": v for e, v in info["floored_frac"].items()}
    metrics |= {f"v_h_absdiff_pred_gt_q{q}": info["v_h_abs_diff_pred_vs_gt"][q] for q in qs}
    metrics |= {f"pred_iou_visible_gt_road_q{q}": v for q, v in info["pred_iou_visible_gt_road"].items()}
    metrics |= {"h2_info_ratio_camera_horizon_over_row": h2["ratio_point"], "h2_info_v_h0": h2["v_h0"]}
    for mg, v in sens.items():
        metrics |= {f"sens_m{mg}_sigma_{e}": x for e, x in v["sigma"].items()}
        metrics[f"sens_m{mg}_n_frames_geom_ok"] = v["n_frames_geom_ok"]
    per_image = [{"image_id": fr["image_id"], "seq_id": fr["seq_id"], "geom_ok": fr["geom"]["ok"],
                  "reason": fr["geom"]["reason"], "v_h": fr["geom"]["v_h"], "slope": fr["geom"]["slope"],
                  "n_rows_fit": fr["geom"]["n_rows_fit"], "pred_road_px": fr["pred_road_px"],
                  "pred_iou_visible_gt_road": fr["pred_iou_visible_gt_road"],
                  "n_eligible": sum(o["eligible"] for o in fr["instances"])} for fr in fp]
    with ForgeRun(stage="debug", task_id=f"METHOD-{HYP_C}-validate", agent=args.agent, split="DEV-synth-v1",
                  prereg_id="METHOD", provenance=prov, mode=args.mode,
                  tags=("method:tau", f"hyp:{HYP_C}", "road:predicted-uem-z1", f"verdict:{out['decision']['verdict']}",
                        f"h1c_confirmed:{h1c['confirmed']}", f"tau_hat:{h1c['tau_hat']}"),
                  config={"hypothesis": HYP_C, "kind": "estimator-validation-confirmatory",
                          "script_sha256": out["script_sha256"], "tau_module_sha256": tau_sha,
                          "trunc_margin_px": PRIMARY_MARGIN, "h_tau1c": h1c, "n_boot": N_BOOT, "bootstrap_seed": SEED,
                          "estimators": list(EST), "rule": out["decision"]["rule"],
                          "pred_mask_tree_sha256": PRED_TREE_SHA256, "verdict": out["decision"]["verdict"]}) as run:
        run.log_artifact_file(out_path, name=f"METHOD-{HYP_C}-validation", artifact_type="diagnostic")
        run.finalize(n_evaluated=len(frames), n_manifest=len(items), metrics=metrics, per_image=per_image,
                     per_component=res["rows"], allow_nan_keys=[k for k, v in metrics.items()
                                                                if isinstance(v, float) and math.isnan(v)])
        print(f"[{HYP_C}] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("extract-instance-ids")
    sub.add_parser("self-test")
    p = sub.add_parser("run")
    p.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--agent", default="claude")
    p.add_argument("--road", default="oracle", choices=("oracle", "predicted"),
                   help="oracle = GT road (H-tau1b, default); predicted = UEM argmax road (H-tau1c, confirmatory)")
    args = ap.parse_args()
    if args.cmd == "run" and args.road == "predicted":
        return cmd_run_predicted(args)
    return {"extract-instance-ids": cmd_extract_instance_ids, "self-test": cmd_self_test, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
