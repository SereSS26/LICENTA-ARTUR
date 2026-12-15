#!/usr/bin/env python3
"""METHOD / H-tau1: does ``tau_hat`` from the hole-filled road mask predict the pixel scale of real objects?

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

Also checked (must hold exactly): hole invariance. The fit on the DEV-synth road WITH the pasted-obstacle holes
(``labelRaw == 1``) equals the fit on road + obstacles (``labelRaw in {1, 2}``) and the fit on Cityscapes
``labelId == 7``, on all 484 frames.

Sub-commands: ``extract-instance-ids`` | ``self-test`` | ``run [--mode online|offline|disabled]``.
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

HYP = "H-tau1"
MANIFEST = WS / "results/g2/d2a/dev_synth_v1.manifest_candidate.json"
MANIFEST_SHA256 = "6829ae07908df266d19a4f053a4ab7de5b0c8b2a71527a654d6dfe24c6bd4ab0"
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


def process_frame(item: dict[str, Any]) -> dict[str, Any]:
    """Geometry fits (3 road variants) + eligible instances for one DEV-synth base frame. Pure function of files."""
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
    g = T.fit_road_geometry(road_cs)
    g_holes = T.fit_road_geometry(road_holes)
    g_full = T.fit_road_geometry(road_full)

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
    return {"image_id": item["image_id"], "cs_id": cs_id, "seq_id": item["seq_id"], "city": city,
            "geom": g.as_dict(), "hole_invariant": bool(g == g_holes == g_full), "inst_consistent": inst_consistent,
            "n_road_px": int(road_cs.sum()), "instances": insts}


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
    a4 = analyse(_synthetic_frames(np.random.default_rng(9), 120, vh_sd=0.0), n_boot=200)
    checks["constant_horizon_not_better"] = a4["decision"]["reference_vs_constant"] != "PER_FRAME_BETTER_THAN_CONSTANT"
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
    res = analyse(frames)
    st_ok = T.self_test()["ok"]
    out = {"what": f"METHOD {HYP}: tau_hat from the hole-filled road mask vs object pixel scale (oracle GT road)",
           "script": "scripts/method_tau_validate.py", "script_sha256": sha256_file(Path(__file__)),
           "tau_module_sha256": sha256_file(WS / "src/roadobs/method/tau.py"), "git_sha": sha, "git_dirty": dirty,
           "env": {"python": platform.python_version(), "numpy": np.__version__,
                   "scipy": __import__("scipy").__version__},
           "constants": {"C_H": T.C_H, "C_W": T.C_W, "H_REF_M": T.H_REF_M, "H_CAM_M": T.H_CAM_M,
                         "W_REF_M": T.W_REF_M, "KEEP_FRAC": T.KEEP_FRAC, "MIN_ROWS": T.MIN_ROWS,
                         "HPX_FLOOR": T.HPX_FLOOR, "MIN_H_PX": MIN_H_PX, "RATIO_MAX": RATIO_MAX,
                         "classes": CLASSES, "road_label_id": ROAD_LABEL_ID},
           "inputs": {"manifest_candidate": str(MANIFEST.relative_to(WS)), "manifest_sha256": MANIFEST_SHA256,
                      **{k: v[1] for k, v in pins.items()}},
           "hole_invariant_frames": n_hole, "inst_consistent_frames": n_cons, "tau_self_test_ok": st_ok,
           **{k: v for k, v in res.items() if k != "rows"},
           "per_frame": [{k: fr[k] for k in ("image_id", "seq_id", "geom", "hole_invariant")} for fr in frames],
           "seconds": round(time.time() - t0, 1)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{HYP}-validation.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    brief = {k: out[k] for k in ("n_frames", "n_frames_geom_ok", "geom_fail_reasons", "hole_invariant_frames",
                                 "n_instances", "n_floored", "sigma", "ratio_point", "ratio_ci95_frame_boot",
                                 "implied_height_m_horizon", "v_h_quantiles", "decision", "seconds")}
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
    per_image = [{"image_id": fr["image_id"], "seq_id": fr["seq_id"], "geom_ok": fr["geom"]["ok"],
                  "reason": fr["geom"]["reason"], "v_h": fr["geom"]["v_h"], "slope": fr["geom"]["slope"],
                  "n_rows_fit": fr["geom"]["n_rows_fit"], "hole_invariant": fr["hole_invariant"],
                  "n_eligible": sum(o["eligible"] for o in fr["instances"])} for fr in frames]
    with ForgeRun(stage="debug", task_id=f"METHOD-{HYP}-validate", agent=args.agent, split="DEV-synth-v1-base",
                  prereg_id="METHOD", provenance=prov, mode=args.mode,
                  tags=("method:tau", f"hyp:{HYP}", "road:gt-oracle", f"verdict:{out['decision']['verdict']}"),
                  config={"hypothesis": HYP, "kind": "estimator-validation", "script_sha256": out["script_sha256"],
                          "tau_module_sha256": out["tau_module_sha256"], "n_boot": N_BOOT, "bootstrap_seed": SEED,
                          "estimators": list(EST), "rule": out["decision"]["rule"],
                          "verdict": out["decision"]["verdict"]}) as run:
        run.log_artifact_file(out_path, name=f"METHOD-{HYP}-validation", artifact_type="diagnostic")
        run.finalize(n_evaluated=len(frames), n_manifest=len(items), metrics=metrics, per_image=per_image,
                     per_component=res["rows"], allow_nan_keys=[k for k, v in metrics.items()
                                                                if isinstance(v, float) and math.isnan(v)])
        print(f"[{HYP}] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)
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
    args = ap.parse_args()
    return {"extract-instance-ids": cmd_extract_instance_ids, "self-test": cmd_self_test, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
