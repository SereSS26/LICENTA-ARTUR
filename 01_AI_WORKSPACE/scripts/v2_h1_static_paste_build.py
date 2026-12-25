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
* ``N1-VAL`` (ADD1 (B)) is NOT built here yet: it needs the N1 generator factored out of
  v2_tiny_rgb_null_control.run_pass (next iteration).

Output: ``data/TRAIN_FIT_H1/v1/<set>/{rgb,target,label}/<image_id>.png`` + ``<set>/manifest.json`` (per-file SHA-256,
paste meta, set digest; the manifest SHA-256 is printed for the DEC-011 proposal). ``manifests/`` is Gemini's and
hash-frozen: the manifest is only *proposed* there. Output paths are guarded lexically (``data/`` holds symlinks).

Usage::

    python scripts/v2_h1_static_paste_build.py plan            # selection only (no image reads)
    python scripts/v2_h1_static_paste_build.py build --set TRAIN-VAL
    python scripts/v2_h1_static_paste_build.py self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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

OUT_ROOT_REL = "data/TRAIN_FIT_H1/v1"
FIT_N = 300
FIT_SEED = 20261225
FIT_EPOCH = 0
VAL_SEED = 20261226
VAL_EPOCH = 0
VAL_N = 296
PINNED_VAL_SET_SHA256 = "23293704a8e0b930dc7bf544e27d0b0d13dde5d139eb23f93e2eee4f09d0c9dc"
SCHEMA = "roadobs.h1_static_paste/v1"
SETS = ("TRAIN-FIT-H1", "TRAIN-VAL")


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
    from roadobs.train_paste import TrainPasteSampler

    if set_name not in SETS:
        raise ValueError(f"set {set_name!r} not in {SETS}")
    root = guard_out_dir(out_root, allow_outside=allow_outside) / set_name
    if (root / "manifest.json").exists():
        raise FileExistsError(f"{root}/manifest.json exists; static sets are write-once")
    if set_name == "TRAIN-FIT-H1":
        sampler, epoch, seed = TrainPasteSampler("train_fit", seed=FIT_SEED), FIT_EPOCH, FIT_SEED
        idx = stratified_fit_indices(sampler.frames, FIT_N)
    else:
        sampler, epoch, seed = TrainPasteSampler("train_val", seed=VAL_SEED), VAL_EPOCH, VAL_SEED
        idx = list(range(VAL_N))
    if limit is not None:
        if not allow_outside:
            raise ValueError("--limit only in self-test")
        idx = idx[:limit]
    t0 = time.time()
    items: list[dict[str, Any]] = []
    digests: list[str] = []
    for k, i in enumerate(idx):
        rgb, target, lab, meta = sampler.sample(epoch, i)
        iid = str(meta["image_id"])
        d = frame_digest(iid, rgb, target, lab)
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
                      "digest": d, "files": files,
                      "n_placed": sum(1 for p in meta["pastes"] if not p.get("dropped")),
                      "pastes": meta["pastes"]})
    sset = set_sha256(digests)
    if set_name == "TRAIN-VAL" and limit is None and sset != PINNED_VAL_SET_SHA256:
        raise RuntimeError(f"TRAIN-VAL set sha {sset[:12]} != pinned {PINNED_VAL_SET_SHA256[:12]} (ValSet parity)")
    man = {"schema": SCHEMA, "set": set_name, "amd": "AMD-V2-S2-H1-01 (d) + ADD1 (B)",
           "role": {"TRAIN-FIT-H1": "FIT", "TRAIN-VAL": "SELECT-dev"}[set_name],
           "tags": ["in-generator", "expert-train-overlap"],
           "sampler": {"role": sampler.role, "seed": seed, "epoch": epoch, "paste_cfg": _cfg_dict(sampler.cfg)},
           "n_frames": len(items), "set_sha256": sset,
           "pinned_val_set_sha256": PINNED_VAL_SET_SHA256 if set_name == "TRAIN-VAL" else None,
           "script_sha256": sha256_bytes(Path(__file__).read_bytes()),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "wall_s": round(time.time() - t0, 1),
           "items": items}
    raw = (json.dumps(man, indent=1, default=_json_default) + "\n").encode("utf-8")
    (root / "manifest.json").write_bytes(raw)
    return {"set": set_name, "n_frames": len(items), "set_sha256": sset, "manifest": str(root / "manifest.json"),
            "manifest_sha256": sha256_bytes(raw), "wall_s": man["wall_s"]}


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
        guard_out_dir(WS / "data" / "TRAIN_FIT_H1" / "v1" / ".." / "v2")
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
    sub.add_parser("self-test")
    a = ap.parse_args(argv)
    if a.cmd == "self-test":
        return self_test()
    if a.cmd == "plan":
        p = plan()
        print(json.dumps({"TRAIN-FIT-H1": {k: v for k, v in p["TRAIN-FIT-H1"].items() if k != "indices"},
                          "TRAIN-VAL": {"n": p["TRAIN-VAL"]["n"]}}, indent=1))
        return 0
    print(json.dumps(build(a.set, WS / OUT_ROOT_REL), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
