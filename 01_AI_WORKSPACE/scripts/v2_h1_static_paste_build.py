#!/usr/bin/env python3
"""V2-S2 H1 · static paste datasets for the H1 expert caches (AMD-V2-S2-H1-01 (d) + ADD1 (B)), CPU only.

Writes the frames that UEM fp32 + FlowCLAS raw will later be cached on (after Gemini's freeze, via the GPU queue):

* ``TRAIN-FIT-H1``: **300** frames of ``train_fit`` (14 cities), stratified by city with largest-remainder
  proportional allocation, inside each city ordered by ``sha256(image_id)``; rendered by
  ``TrainPasteSampler("train_fit", seed=20261225)`` at ``epoch = 0`` with the default ``PasteConfig``
  (``cs_obj_prob = 0``, ``n1_neg_prob = 0``).
* ``TRAIN-VAL``: all 296 ``train_val`` frames, ``TrainPasteSampler("train_val", seed=20261226)`` at ``VAL_EPOCH = 0``
  (the exact ``ValSet`` of v2_tiny_rgb_train). The per-frame digest is the ``ValSet`` digest, so the build refuses
  unless the recomputed ``val_set_sha256`` equals the pinned ``23293704…`` of pilot1 / pilot2 / their null controls.
* ``N1-VAL`` (ADD1 (B) + ADD2 (d)): all 296 ``train_val`` frames rendered by the N1 generator of the null control
  (``v2_tiny_rgb_null_control.NullPasteSampler("n1", seed=20261227)``, ``VAL_EPOCH = 0``: same-frame road patches,
  same ``train_paste`` blend). The **N1 base** of every frame is the same frame without any COCO / N1 paste
  (``NullPasteSampler("clean")``), its digest is stored per item and as ``n1_base_set_sha256`` (positive-control
  binding, audit #79 corr. 3). "Clean road" for the H1 FP count = ``label == 0`` outside the Chebyshev dilation by
  ``CLEAN_HALO_PX = 4`` of (patch ∪ ignored halo) = ``target != 0`` (``clean_road_mask``), so a response to the
  2 px ring cue of ``h1_input_ring2px_v1`` can never count as a clean FP.

Provenance (audit #79 corr. 4): every manifest records ``git_sha``, ``git_clean`` (a real build refuses a dirty
tree), ``train_paste_sha256`` (+ ``null_control_sha256`` for N1-VAL) and ``script_sha256``. ``verify-rebuild``
re-renders every frame from the recorded sampler parameters and checks frame digests, per-file SHA-256, decoded
PNG digests and the set digest(s) (Gemini's independent rebuild before DEC-011).

Output: ``data/TRAIN_FIT_H1/v2/<set>/{rgb,target,label}/<image_id>.png`` + ``<set>/manifest.json`` (v1 = iter #79
build without provenance fields, kept untouched for the audit trail; same frames, same set digests). ``manifests/``
is Gemini's and hash-frozen: the manifest is only *proposed* there. Output paths are guarded lexically.

Usage::

    python scripts/v2_h1_static_paste_build.py plan            # selection only (no image reads)
    python scripts/v2_h1_static_paste_build.py build --set TRAIN-VAL
    python scripts/v2_h1_static_paste_build.py verify-rebuild --set TRAIN-VAL
    python scripts/v2_h1_static_paste_build.py self-test
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[1]
for _p in (WS / "src", WS / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

OUT_ROOT_REL = "data/TRAIN_FIT_H1/v2"
FIT_N = 300
FIT_SEED = 20261225
FIT_EPOCH = 0
VAL_SEED = 20261226
VAL_EPOCH = 0
VAL_N = 296
PINNED_VAL_SET_SHA256 = "23293704a8e0b930dc7bf544e27d0b0d13dde5d139eb23f93e2eee4f09d0c9dc"
# v1 (iter #79) set digests: the v2 rebuild must reproduce them bit for bit
PINNED_V1_SET_SHA256 = {"TRAIN-FIT-H1": "760e37920080eb4f56e7a5363195a1b7b5152b145f4e9f7750cdd761cfe19403",
                        "TRAIN-VAL": PINNED_VAL_SET_SHA256}
N1_SEED = 20261227          # NullControlCfg.n1_seed of the Tiny RGB null controls
N1_N = 296
CLEAN_HALO_PX = 4           # ADD2 (d): clean = label 0 outside dilate(target != 0, 4 px)
SCHEMA = "roadobs.h1_static_paste/v2"
SETS = ("TRAIN-FIT-H1", "TRAIN-VAL", "N1-VAL")
TRAIN_PASTE_REL = "src/roadobs/train_paste.py"
NULL_CONTROL_REL = "scripts/v2_tiny_rgb_null_control.py"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def frame_digest(image_id: str, rgb: np.ndarray, target: np.ndarray, lab: np.ndarray) -> str:
    """Identical to v2_tiny_rgb_train.ValSet.__getitem__ digest."""
    h = hashlib.sha256()
    for part in (image_id.encode(), rgb.tobytes(), target.tobytes(), lab.tobytes()):
        h.update(sha256_bytes(part).encode())
    return h.hexdigest()


def set_sha256(digests: list[str]) -> str:
    """Identical to v2_tiny_rgb_train.val_set_sha256."""
    return sha256_bytes("".join(f"{i}:{d}\n" for i, d in enumerate(digests)).encode())


def git_head_clean() -> tuple[str, bool]:
    head = subprocess.run(["git", "-C", str(WS), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=False).stdout.strip()
    st = subprocess.run(["git", "-C", str(WS), "status", "--porcelain"], capture_output=True, text=True, check=False)
    return head, st.returncode == 0 and not st.stdout.strip()


def clean_road_mask(target: np.ndarray, label: np.ndarray, halo_px: int = CLEAN_HALO_PX) -> np.ndarray:
    """ADD2 (d): road (``label == 0``) outside the Chebyshev dilation by ``halo_px`` of ``target != 0``."""
    from scipy import ndimage

    occ = target != 0
    if halo_px > 0 and occ.any():
        occ = ndimage.binary_dilation(occ, structure=np.ones((2 * halo_px + 1, 2 * halo_px + 1), bool))
    return (label == 0) & ~occ


def _samplers(set_name: str) -> tuple[Any, int, int, list[int], Any]:
    """(sampler, epoch, seed, indices, base sampler or None) — the single definition used by build and verify."""
    from roadobs.train_paste import TrainPasteSampler

    if set_name == "TRAIN-FIT-H1":
        sm = TrainPasteSampler("train_fit", seed=FIT_SEED)
        return sm, FIT_EPOCH, FIT_SEED, stratified_fit_indices(sm.frames, FIT_N), None
    if set_name == "TRAIN-VAL":
        return TrainPasteSampler("train_val", seed=VAL_SEED), VAL_EPOCH, VAL_SEED, list(range(VAL_N)), None
    from v2_tiny_rgb_null_control import VAL_EPOCH as NC_EPOCH, NullPasteSampler

    sm = NullPasteSampler("n1", seed=N1_SEED)
    if len(sm) != N1_N:
        raise ValueError(f"N1 pool has {len(sm)} frames, expected {N1_N}")
    return sm, NC_EPOCH, N1_SEED, list(range(N1_N)), NullPasteSampler("clean", seed=N1_SEED)


def stratified_fit_indices(frames: list[dict[str, Any]], n: int = FIT_N) -> list[int]:
    """Largest-remainder proportional allocation over cities; inside a city, order by sha256(image_id)."""
    by_city: dict[str, list[int]] = {}
    for i, f in enumerate(frames):
        by_city.setdefault(str(f["city"]), []).append(i)
    total = len(frames)
    if not 0 < n <= total:
        raise ValueError(f"n={n} outside (0, {total}]")
    quota = {c: n * len(ix) / total for c, ix in by_city.items()}
    alloc = {c: int(q) for c, q in quota.items()}
    rest = n - sum(alloc.values())
    for c in sorted(by_city, key=lambda c: (-(quota[c] - alloc[c]), c))[:rest]:
        alloc[c] += 1
    out: list[int] = []
    for c in sorted(by_city):
        ix = sorted(by_city[c], key=lambda i: sha256_bytes(str(frames[i]["image_id"]).encode()))
        out.extend(ix[: alloc[c]])
    return sorted(out, key=lambda i: (str(frames[i]["city"]), sha256_bytes(str(frames[i]["image_id"]).encode())))


def guard_out_dir(out_root: Path, *, allow_outside: bool = False) -> Path:
    """Lexical guard (no resolve: data/ contains symlinks): the output must be WS/data/TRAIN_FIT_H1/v1."""
    p = Path(os.path.normpath(str(out_root if out_root.is_absolute() else WS / out_root)))
    want = Path(os.path.normpath(str(WS / OUT_ROOT_REL)))
    if p != want and not allow_outside:
        raise ValueError(f"output {p} != {want} (lexical guard)")
    return p


def plan() -> dict[str, Any]:
    from roadobs.train_paste import TrainPasteSampler

    fit = TrainPasteSampler("train_fit", seed=FIT_SEED)
    idx = stratified_fit_indices(fit.frames, FIT_N)
    cities: dict[str, int] = {}
    for i in idx:
        cities[fit.frames[i]["city"]] = cities.get(fit.frames[i]["city"], 0) + 1
    val = TrainPasteSampler("train_val", seed=VAL_SEED)
    if len(val) != VAL_N:
        raise ValueError(f"train_val has {len(val)} frames, expected {VAL_N}")
    return {"TRAIN-FIT-H1": {"n": len(idx), "pool": len(fit), "per_city": cities,
                             "image_ids": [fit.frames[i]["image_id"] for i in idx], "indices": idx},
            "TRAIN-VAL": {"n": VAL_N, "indices": list(range(VAL_N))}}


def _write_png(path: Path, arr: np.ndarray) -> str:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".png.tmp")
    Image.fromarray(arr).save(tmp, format="PNG", compress_level=6)
    os.replace(tmp, path)
    return sha256_bytes(path.read_bytes())


def build(set_name: str, out_root: Path, *, limit: int | None = None, allow_outside: bool = False) -> dict[str, Any]:
    from PIL import Image

    if set_name not in SETS:
        raise ValueError(f"set {set_name!r} not in {SETS}")
    root = guard_out_dir(out_root, allow_outside=allow_outside) / set_name
    head, clean = git_head_clean()
    if not clean and not allow_outside:
        raise ValueError("audit #79 corr. 4: a real static-set build requires a clean git tree (commit first)")
    if (root / "manifest.json").exists():
        raise FileExistsError(f"{root}/manifest.json exists; static sets are write-once")
    script_sha = sha256_bytes(Path(__file__).read_bytes())
    sampler, epoch, seed, idx, base_sampler = _samplers(set_name)
    if limit is not None:
        if not allow_outside:
            raise ValueError("--limit only in self-test")
        idx = idx[:limit]
    t0 = time.time()
    items: list[dict[str, Any]] = []
    digests: list[str] = []
    base_digests: list[str] = []
    for k, i in enumerate(idx):
        rgb, target, lab, meta = sampler.sample(epoch, i)
        iid = str(meta["image_id"])
        d = frame_digest(iid, rgb, target, lab)
        extra: dict[str, Any] = {}
        if base_sampler is not None:
            b_rgb, b_t, b_l, b_meta = base_sampler.sample(epoch, i)
            if str(b_meta["image_id"]) != iid or b_meta["pastes"]:
                raise RuntimeError(f"N1 base frame mismatch for {iid}")
            bd = frame_digest(iid, b_rgb, b_t, b_l)
            base_digests.append(bd)
            extra = {"n1_base_digest": bd, "n_clean_px": int(clean_road_mask(target, lab).sum()),
                     "n_road_px": int((lab == 0).sum())}
        files = {}
        for kind, arr in (("rgb", rgb), ("target", target), ("label", lab)):
            rel = Path(set_name) / kind / f"{iid}.png"
            files[kind] = {"path": str(rel), "sha256": _write_png(root.parent / rel, arr)}
        # read back: PNG is lossless, the digest of the decoded files must equal the in-memory digest
        back = [np.array(Image.open(root.parent / files[kd]["path"])) for kd in ("rgb", "target", "label")]
        if frame_digest(iid, *back) != d:
            raise RuntimeError(f"PNG round-trip digest mismatch for {iid}")
        digests.append(d)
        items.append({"i": k, "sampler_index": int(i), "image_id": iid, "city": meta.get("city"),
                      "digest": d, "files": files, **extra,
                      "n_placed": sum(1 for p in meta["pastes"] if not p.get("dropped")),
                      "pastes": meta["pastes"]})
    sset = set_sha256(digests)
    if limit is None and set_name in PINNED_V1_SET_SHA256 and sset != PINNED_V1_SET_SHA256[set_name]:
        raise RuntimeError(f"{set_name} set sha {sset[:12]} != pinned {PINNED_V1_SET_SHA256[set_name][:12]} "
                           "(ValSet / v1 parity)")
    if sha256_bytes(Path(__file__).read_bytes()) != script_sha:
        raise RuntimeError("builder changed on disk during the build")
    man = {"schema": SCHEMA, "set": set_name, "amd": "AMD-V2-S2-H1-01 (d) + ADD1 (B) + ADD2 (d)",
           "role": {"TRAIN-FIT-H1": "FIT", "TRAIN-VAL": "SELECT-dev", "N1-VAL": "N1-gate"}[set_name],
           "tags": ["in-generator", "expert-train-overlap"] + (["null-control:N1"] if base_sampler else []),
           "sampler": {"role": getattr(sampler, "role", "train_val"), "kind": getattr(sampler, "kind", "coco"),
                       "seed": seed, "epoch": epoch, "paste_cfg": _cfg_dict(sampler.cfg)},
           "n_frames": len(items), "set_sha256": sset,
           "pinned_val_set_sha256": PINNED_VAL_SET_SHA256 if set_name == "TRAIN-VAL" else None,
           "n1_base_set_sha256": set_sha256(base_digests) if base_sampler is not None else None,
           "clean_halo_px": CLEAN_HALO_PX if base_sampler is not None else None,
           "git_sha": head, "git_clean": bool(clean),
           "train_paste_sha256": sha256_bytes((WS / TRAIN_PASTE_REL).read_bytes()),
           "null_control_sha256": sha256_bytes((WS / NULL_CONTROL_REL).read_bytes()) if base_sampler else None,
           "script_sha256": script_sha,
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "wall_s": round(time.time() - t0, 1),
           "items": items}
    raw = (json.dumps(man, indent=1, default=_json_default) + "\n").encode("utf-8")
    (root / "manifest.json").write_bytes(raw)
    return {"set": set_name, "n_frames": len(items), "set_sha256": sset, "manifest": str(root / "manifest.json"),
            "manifest_sha256": sha256_bytes(raw), "wall_s": man["wall_s"], "git_sha": head, "git_clean": clean,
            "n1_base_set_sha256": man["n1_base_set_sha256"]}


def verify_rebuild(set_name: str, out_root: Path, *, allow_outside: bool = False) -> dict[str, Any]:
    """Audit #79 corr. 4: independent re-render of every frame vs the manifest (digests, file SHA, decoded PNGs)."""
    from PIL import Image

    root = guard_out_dir(out_root, allow_outside=allow_outside) / set_name
    raw = (root / "manifest.json").read_bytes()
    man = json.loads(raw.decode("utf-8"))
    problems: list[str] = []
    if man.get("schema") != SCHEMA or man.get("set") != set_name:
        problems.append(f"schema/set {man.get('schema')!r}/{man.get('set')!r}")
    if man.get("git_clean") is not True and not allow_outside:
        problems.append("manifest git_clean is not true")
    for key, rel in (("train_paste_sha256", TRAIN_PASTE_REL),) + (
            (("null_control_sha256", NULL_CONTROL_REL),) if set_name == "N1-VAL" else ()):
        if man.get(key) != sha256_bytes((WS / rel).read_bytes()):
            problems.append(f"{key} != current {rel}")
    sampler, epoch, seed, idx, base_sampler = _samplers(set_name)
    items = man.get("items") or []
    if (man.get("sampler") or {}).get("seed") != seed or (man.get("sampler") or {}).get("epoch") != epoch:
        problems.append("sampler seed/epoch differ")
    if not allow_outside and len(items) != len(idx):
        problems.append(f"n_items {len(items)} != {len(idx)}")
    digests, base_digests = [], []
    for it in items:
        i = int(it["sampler_index"])
        if not allow_outside and idx[int(it["i"])] != i:
            problems.append(f"item {it['i']}: sampler_index {i} != selection {idx[int(it['i'])]}")
        rgb, target, lab, meta = sampler.sample(epoch, i)
        iid = str(meta["image_id"])
        d = frame_digest(iid, rgb, target, lab)
        if iid != it["image_id"] or d != it["digest"]:
            problems.append(f"{it['image_id']}: re-rendered digest differs")
        back = []
        for kd in ("rgb", "target", "label"):
            fb = (root.parent / it["files"][kd]["path"]).read_bytes()
            if sha256_bytes(fb) != it["files"][kd]["sha256"]:
                problems.append(f"{iid}/{kd}: file sha256 differs")
            back.append(np.array(Image.open(io.BytesIO(fb))))
        if frame_digest(iid, *back) != d:
            problems.append(f"{iid}: decoded PNG digest != re-rendered digest")
        digests.append(d)
        if base_sampler is not None:
            b = base_sampler.sample(epoch, i)
            bd = frame_digest(iid, *b[:3])
            base_digests.append(bd)
            if bd != it.get("n1_base_digest") or int(clean_road_mask(target, lab).sum()) != it.get("n_clean_px"):
                problems.append(f"{iid}: N1 base digest / clean mask differs")
    if set_sha256(digests) != man.get("set_sha256"):
        problems.append("set_sha256 differs")
    if not allow_outside and set_name in PINNED_V1_SET_SHA256 and man.get("set_sha256") != PINNED_V1_SET_SHA256[set_name]:
        problems.append("set_sha256 != pinned v1 / ValSet digest")
    if base_sampler is not None and set_sha256(base_digests) != man.get("n1_base_set_sha256"):
        problems.append("n1_base_set_sha256 differs")
    return {"set": set_name, "verdict": "PASS" if not problems else "FAIL", "n_items": len(items),
            "manifest_sha256": sha256_bytes(raw), "set_sha256": man.get("set_sha256"),
            "n1_base_set_sha256": man.get("n1_base_set_sha256"), "problems": problems[:50]}


def _cfg_dict(cfg: Any) -> dict[str, Any]:
    from dataclasses import asdict

    return asdict(cfg)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def self_test() -> int:
    c: dict[str, bool] = {}
    synth = [{"image_id": f"{c}_{i:06d}", "city": c} for c, n in (("a", 50), ("b", 30), ("c", 20)) for i in range(n)]
    s1 = stratified_fit_indices(synth, 10)
    c["strat_deterministic_and_proportional"] = (
        s1 == stratified_fit_indices(list(synth), 10) and len(s1) == len(set(s1)) == 10
        and [sum(1 for i in s1 if synth[i]["city"] == k) for k in "abc"] == [5, 3, 2])
    c["strat_order_independent"] = sorted(synth[i]["image_id"] for i in s1) == sorted(
        synth[::-1][i]["image_id"] for i in stratified_fit_indices(synth[::-1], 10))
    try:
        stratified_fit_indices(synth, 0)
        c["strat_bad_n_refused"] = False
    except ValueError:
        c["strat_bad_n_refused"] = True
    pl = plan()
    fit = pl["TRAIN-FIT-H1"]
    c["plan_fit_300_14_cities"] = fit["n"] == FIT_N and len(fit["per_city"]) == 14 and min(fit["per_city"].values()) >= 1
    c["plan_val_296"] = pl["TRAIN-VAL"]["n"] == VAL_N
    try:
        guard_out_dir(WS / "data" / "TRAIN_FIT_H1" / "v2" / ".." / "v1")
        c["out_guard_lexical"] = False
    except ValueError:
        c["out_guard_lexical"] = guard_out_dir(WS / OUT_ROOT_REL) == WS / OUT_ROOT_REL
    try:
        from roadobs.train_paste import TrainPasteSampler

        TrainPasteSampler("train_cal")
        c["train_cal_refused"] = False
    except ValueError:
        c["train_cal_refused"] = True
    # 2-frame mini build of TRAIN-VAL in /var/tmp; frame digests == v2_tiny_rgb_train.ValSet digests
    with tempfile.TemporaryDirectory(dir="/var/tmp") as td:
        r = build("TRAIN-VAL", Path(td), limit=2, allow_outside=True)
        man = json.loads(Path(r["manifest"]).read_text(encoding="utf-8"))
        from v2_tiny_rgb_train import TrainCfg, ValSet

        vs = ValSet(TrainCfg())
        c["valset_digest_parity"] = [vs[i]["digest"] for i in range(2)] == [it["digest"] for it in man["items"]]
        c["manifest_file_shas"] = all(
            hashlib.sha256((Path(td) / f["path"]).read_bytes()).hexdigest() == f["sha256"]
            for it in man["items"] for f in it["files"].values())
        c["manifest_tags_role"] = man["tags"] == ["in-generator", "expert-train-overlap"] and man["role"] == "SELECT-dev"
        try:
            build("TRAIN-VAL", Path(td), limit=2, allow_outside=True)
            c["write_once"] = False
        except FileExistsError:
            c["write_once"] = True
        # audit #79 corr. 4: provenance fields + verify-rebuild (PASS on the mini build, FAIL after a tamper)
        c["manifest_provenance_fields"] = (len(str(man.get("git_sha"))) == 40 and isinstance(man.get("git_clean"), bool)
                                           and man.get("train_paste_sha256") == sha256_bytes(
                                               (WS / TRAIN_PASTE_REL).read_bytes()))
        vr = verify_rebuild("TRAIN-VAL", Path(td), allow_outside=True)
        c["verify_rebuild_pass"] = vr["verdict"] == "PASS" and vr["n_items"] == 2
        # ADD2 (d): N1-VAL mini build; digests == null-control PassDataset; base == clean pass; 4 px clean halo
        r1 = build("N1-VAL", Path(td), limit=2, allow_outside=True)
        m1 = json.loads(Path(r1["manifest"]).read_text(encoding="utf-8"))
        from v2_tiny_rgb_null_control import PassDataset

        pn1, pcl = PassDataset("n1", N1_SEED, 2), PassDataset("clean", N1_SEED, 2)
        c["n1_digest_parity_with_null_control"] = [pn1[i]["digest"] for i in range(2)] == [
            it["digest"] for it in m1["items"]]
        c["n1_base_is_clean_pass"] = ([pcl[i]["digest"] for i in range(2)] == [it["n1_base_digest"]
                                                                               for it in m1["items"]]
                                      and m1["n1_base_set_sha256"] == set_sha256([pcl[i]["digest"]
                                                                                  for i in range(2)]))
        from PIL import Image as _I

        it0 = next(it for it in m1["items"] if it["n_placed"] > 0)
        t0 = np.array(_I.open(Path(td) / it0["files"]["target"]["path"]))
        l0 = np.array(_I.open(Path(td) / it0["files"]["label"]["path"]))
        from scipy import ndimage as _nd

        ring = _nd.binary_dilation(t0 == 1, structure=np.ones((5, 5), bool)) & (t0 != 1)
        cm = clean_road_mask(t0, l0)
        c["n1_clean_mask_excludes_ring_and_halo"] = (not (cm & ring).any() and not (cm & (t0 != 0)).any()
                                                     and 0 < it0["n_clean_px"] < it0["n_road_px"]
                                                     and m1["clean_halo_px"] == CLEAN_HALO_PX)
        c["n1_verify_rebuild_pass"] = verify_rebuild("N1-VAL", Path(td), allow_outside=True)["verdict"] == "PASS"
        tp_ = Path(td) / it0["files"]["rgb"]["path"]
        arr = np.array(_I.open(tp_))
        arr[0, 0, 0] ^= 1
        _I.fromarray(arr).save(tp_, format="PNG")
        vt = verify_rebuild("N1-VAL", Path(td), allow_outside=True)
        c["verify_rebuild_detects_tamper"] = vt["verdict"] == "FAIL" and any("file sha256" in x for x in vt["problems"])
    _orig = globals()["git_head_clean"]
    globals()["git_head_clean"] = lambda: ("0" * 40, False)
    try:
        build("N1-VAL", WS / OUT_ROOT_REL)
        c["real_build_dirty_tree_refused"] = False
    except ValueError as e:
        c["real_build_dirty_tree_refused"] = "clean git tree" in str(e)
    finally:
        globals()["git_head_clean"] = _orig
    try:
        build("TRAIN-VAL", WS / OUT_ROOT_REL, limit=2)
        c["limit_outside_selftest_refused"] = False
    except ValueError:
        c["limit_outside_selftest_refused"] = True
    n_ok = sum(bool(v) for v in c.values())
    print(json.dumps({"v2_h1_static_paste_build_self_test": "PASS" if n_ok == len(c) else "FAIL",
                      "n_checks": len(c), "n_pass": n_ok, **c}, indent=2))
    return 0 if n_ok == len(c) else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    b = sub.add_parser("build")
    b.add_argument("--set", choices=SETS, required=True)
    vr = sub.add_parser("verify-rebuild")
    vr.add_argument("--set", choices=SETS, required=True)
    sub.add_parser("self-test")
    a = ap.parse_args(argv)
    if a.cmd == "self-test":
        return self_test()
    if a.cmd == "plan":
        p = plan()
        print(json.dumps({"TRAIN-FIT-H1": {k: v for k, v in p["TRAIN-FIT-H1"].items() if k != "indices"},
                          "TRAIN-VAL": {"n": p["TRAIN-VAL"]["n"]}}, indent=1))
        return 0
    if a.cmd == "verify-rebuild":
        r = verify_rebuild(a.set, WS / OUT_ROOT_REL)
        print(json.dumps(r, indent=1))
        return 0 if r["verdict"] == "PASS" else 1
    print(json.dumps(build(a.set, WS / OUT_ROOT_REL), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
