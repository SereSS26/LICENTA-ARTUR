"""TRAIN-CAL v1 score-cache reader for PREREG_V2 regime (b) (audit #65 corr. 1, Claude).

Regime (b) freezes thresholds on TRAIN-CAL v1 before any CONFIRM read, so a slot is usable only when:

1. the manifest is the frozen one: ``sha256(manifests/train_cal_v1.manifest.json) == TRAIN_CAL_MANIFEST_SHA256``
   (the unfrozen copy in ``results/v2/`` is accepted only with ``allow_unfrozen=True``, EXPLORE dry runs);
2. the slot's ``cache_key`` recomputed here from a *pinned* spec (model, checkpoint pins, manifest SHA, preproc,
   runner code SHA, extra, ``git_sha``) equals ``cache_meta.cache_key``. Runner code and checkpoint pins are read from
   ``git show <cache git_sha>:<file>``, i.e. the exact code the worker ran (the runners refuse checkpoints whose
   SHA-256 differs from these pins at load, so the pins are the checkpoints that produced the maps);
3. ``frames.jsonl`` holds exactly the manifest's 295 ``image_id`` (same order, no duplicates) and its SHA-256 is the
   one in ``cache_meta``; optionally every ``.npz`` is re-hashed against its ``frames.jsonl`` SHA.

Read-only: nothing under ``cache/``, ``manifests/`` or ``results/`` is written.
"""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from roadobs.cache_io import (CACHE_ROOT, CachePolicyError, compute_cache_key, load_cache_meta, sha256_file,
                              slot_dir)

WS = Path(__file__).resolve().parents[2]
SPLIT = "TRAIN-CAL-v1"
TRAIN_CAL_MANIFEST_SHA256 = "d3e0f272e5995caa33d90db4bfd040eaf8f480972ff2ecc738ed6490fb337672"
TRAIN_SPLITS_SHA256 = "dfc2943760ea01e9d3b444489503fc470e70c2df252ce8522808924c38f7ff90"
FROZEN_MANIFEST = WS / "manifests" / "train_cal_v1.manifest.json"
UNFROZEN_MANIFEST = WS / "results" / "v2" / "train_cal_v1.manifest.json"
N_FRAMES = 295

FLOWCLAS_RUNNER = "src/roadobs/inference/flowclas.py"
UEM_FILES = {"uem_dd.py": "src/roadobs/inference/uem_dd.py", "eval_uem_dd.py": "scripts/eval_uem_dd.py",
             "uem_fast.py": "src/roadobs/inference/uem_fast.py"}
UEM_CHANNELS = ["llr", "ood", "idd_max_logit", "idd_under_ood", "sem_argmax"]

# One entry per TRAIN-CAL slot = one score variant. Pinned here (not read back from cache_meta), so a slot written
# with another preproc / SAM setting cannot pass by being self-consistent.
SLOT_SPECS: dict[str, dict[str, Any]] = {
    "flowclas_raw": {"family": "flowclas", "use_sam": False, "sam_points_per_side": None,
                     "sam_points_per_batch": None},
    "flowclas_official_sam": {"family": "flowclas", "use_sam": True, "sam_points_per_side": 32,
                              "sam_points_per_batch": 64},
    "uem_dd_z1_tf32_wb9_naive": {"family": "uem", "preproc": {"window": [518, 1036], "stride": [140, 140],
                                                              "precision": "tf32", "z": 1,
                                                              "fast": {"window_batch": 9, "attn": "naive"}}},
    # iter #66: same variant as the LaF-229 CONFIRM cache (upstream fp32, no fast path) -> regime (b) without a
    # precision deviation (audit #65 risk 1). Slot produced by job V2-10-uem-traincal295-fp32-cache.
    "uem_dd_z1_fp32": {"family": "uem", "preproc": {"window": [518, 1036], "stride": [140, 140], "precision": "fp32",
                                                    "z": 1}},
}


def locate_manifest(*, allow_unfrozen: bool = False) -> tuple[Path, bool]:
    """Return (manifest path, frozen?). Refuses any copy whose SHA-256 is not the pinned TRAIN-CAL v1 hash."""
    if FROZEN_MANIFEST.exists():
        got = sha256_file(FROZEN_MANIFEST)
        if got != TRAIN_CAL_MANIFEST_SHA256:
            raise CachePolicyError(f"{FROZEN_MANIFEST.relative_to(WS)} sha256 {got} != pinned TRAIN-CAL v1 "
                                   f"{TRAIN_CAL_MANIFEST_SHA256}: the frozen copy is not byte-identical")
        return FROZEN_MANIFEST, True
    if not allow_unfrozen:
        raise CachePolicyError("TRAIN-CAL v1 is not frozen in manifests/ yet (audit #65: Gemini DEC + "
                               "verify_hashes generate); regime (b) thresholds cannot be fitted")
    got = sha256_file(UNFROZEN_MANIFEST)
    if got != TRAIN_CAL_MANIFEST_SHA256:
        raise CachePolicyError(f"{UNFROZEN_MANIFEST.relative_to(WS)} sha256 {got} != {TRAIN_CAL_MANIFEST_SHA256}")
    return UNFROZEN_MANIFEST, False


def git_blob(git_sha: str, relpath: str) -> bytes:
    res = subprocess.run(["git", "-C", str(WS), "show", f"{git_sha}:./{relpath}"], capture_output=True, timeout=60)
    if res.returncode != 0:
        raise CachePolicyError(f"git show {git_sha[:12]}:{relpath} failed: {res.stderr.decode(errors='replace')[:200]}")
    return res.stdout


def pinned_dict(source: bytes, name: str) -> dict[str, str]:
    """Literal value of the module-level ``name = {...}`` (annotated or not) in a Python source blob."""
    for node in ast.parse(source).body:
        target = (node.target if isinstance(node, ast.AnnAssign) else
                  node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None)
        if isinstance(target, ast.Name) and target.id == name and node.value is not None:
            val = ast.literal_eval(node.value)
            if isinstance(val, dict):
                return val
    raise CachePolicyError(f"no literal {name} in source")


def expected_cache_key(tag: str, git_sha: str, manifest_sha256: str) -> tuple[str, dict[str, Any]]:
    """Recompute the writer's ``compute_cache_key`` for ``tag`` at the worker commit ``git_sha``."""
    spec = SLOT_SPECS.get(tag)
    if spec is None:
        raise CachePolicyError(f"no pinned TRAIN-CAL spec for slot {tag!r} (one slot = one registered variant)")
    if spec["family"] == "flowclas":
        src = git_blob(git_sha, FLOWCLAS_RUNNER)
        pins = pinned_dict(src, "CKPT_SHA256")
        use_sam = bool(spec["use_sam"])
        runner_sha = hashlib.sha256(src).hexdigest()
        key = compute_cache_key(
            model_name="flowclas_city_v1",
            ckpt_sha256={k: v for k, v in pins.items() if use_sam or k != "sam2.1_hiera_large.pt"},
            manifest_sha256=manifest_sha256,
            preproc_spec={"divisor": 14, "pad_value": 0, "norm": "IMAGENET", "use_sam": use_sam,
                          "sam_points_per_side": spec["sam_points_per_side"],
                          "sam_points_per_batch": spec["sam_points_per_batch"], "sam2_build_cuda": 0},
            runner_code_sha256=runner_sha,
            extra={"limit": None},
            git_sha=git_sha,
        )
        return key, {"runner_code_sha256": runner_sha, "ckpt_pins": sorted(pins)}
    files = {n: r for n, r in UEM_FILES.items() if n != "uem_fast.py" or "fast" in spec["preproc"]}
    code_sha = {name: hashlib.sha256(git_blob(git_sha, rel)).hexdigest() for name, rel in files.items()}
    pins = pinned_dict(git_blob(git_sha, UEM_FILES["uem_dd.py"]), "CKPT_SHA256")
    key = compute_cache_key(model_name="UEM-D-D", ckpt_sha256=pins, manifest_sha256=manifest_sha256,
                            preproc_spec=spec["preproc"], runner_code_sha256=json.dumps(code_sha, sort_keys=True),
                            extra={"channels": list(UEM_CHANNELS)}, git_sha=git_sha)
    return key, {"code_sha256": code_sha, "ckpt_sha256": pins}


def check_frame_ids(rec_ids: list[str], manifest_items: list[dict[str, Any]]) -> None:
    ids = [str(it["image_id"]) for it in manifest_items]
    if len(ids) != N_FRAMES or len(set(ids)) != N_FRAMES:
        raise CachePolicyError(f"manifest has {len(ids)} items / {len(set(ids))} unique ids, expected {N_FRAMES}")
    if len(rec_ids) != len(set(rec_ids)):
        raise CachePolicyError("frames.jsonl has duplicate image_id")
    if rec_ids != ids:
        missing, extra = sorted(set(ids) - set(rec_ids)), sorted(set(rec_ids) - set(ids))
        raise CachePolicyError(f"frames.jsonl ids != manifest ids (missing {missing[:3]}, extra {extra[:3]}, "
                               f"order equal as sets: {not missing and not extra})")


def open_slot(tag: str, *, allow_unfrozen: bool = False, verify_frames: bool = False,
              cache_root: Path = CACHE_ROOT) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[dict[str, Any]],
                                                       dict[str, Any]]:
    """Return (cache_meta, records by image_id, manifest items, verification report) or raise CachePolicyError."""
    manifest_path, frozen = locate_manifest(allow_unfrozen=allow_unfrozen)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("split") != SPLIT or manifest.get("source_splits_sha256") not in (None, TRAIN_SPLITS_SHA256):
        raise CachePolicyError(f"manifest split {manifest.get('split')!r} / source_splits_sha256 "
                               f"{manifest.get('source_splits_sha256')!r} != TRAIN-CAL v1 pins")
    d = slot_dir(cache_root, SPLIT, tag)
    raw_meta = json.loads((d / "cache_meta.json").read_text(encoding="utf-8"))
    git_sha = str(raw_meta.get("git_sha", ""))
    key, detail = expected_cache_key(tag, git_sha, TRAIN_CAL_MANIFEST_SHA256)
    meta, recs = load_cache_meta(d, expected_cache_key=key, expected_git_sha=git_sha)
    if meta.get("split") != SPLIT or meta.get("tag") != tag or int(meta.get("n_frames", -1)) != N_FRAMES:
        raise CachePolicyError(f"slot meta split/tag/n_frames = {meta.get('split')}/{meta.get('tag')}/"
                               f"{meta.get('n_frames')} != {SPLIT}/{tag}/{N_FRAMES}")
    if "runner_code_sha256" in meta and meta["runner_code_sha256"] != detail.get("runner_code_sha256"):
        raise CachePolicyError("runner_code_sha256 in cache_meta != sha256 of the runner at the cache git_sha")
    if "code_sha256" in meta and meta["code_sha256"] != detail.get("code_sha256"):
        raise CachePolicyError("code_sha256 in cache_meta != sha256 of the UEM code at the cache git_sha")
    rec_ids = [json.loads(ln)["image_id"] for ln in (d / "frames.jsonl").read_text(encoding="utf-8").splitlines()
               if ln.strip()]
    check_frame_ids(rec_ids, manifest["items"])
    n_hashed = 0
    if verify_frames:
        for iid in rec_ids:
            rec = recs[iid]
            if sha256_file(d / rec["file"]) != rec["sha256"]:
                raise CachePolicyError(f"npz SHA-256 mismatch for {iid} in {tag}")
            n_hashed += 1
    report = {"tag": tag, "manifest": str(manifest_path.relative_to(WS)), "manifest_frozen": frozen,
              "manifest_sha256": TRAIN_CAL_MANIFEST_SHA256, "cache_key": key, "git_sha": git_sha,
              "frames_jsonl_sha256": meta["frames_jsonl_sha256"], "n_frames": len(rec_ids),
              "npz_rehashed": n_hashed, "ok": True}
    return meta, recs, manifest["items"], report


def _self_test() -> int:
    ok: dict[str, bool] = {}
    items = [{"image_id": f"f{i}"} for i in range(N_FRAMES)]
    ids = [it["image_id"] for it in items]
    check_frame_ids(ids, items)
    for name, bad in (("missing_id_refused", ids[:-1]), ("extra_id_refused", ids + ["x"]),
                      ("dup_id_refused", ids[:-1] + [ids[0]]), ("order_refused", ids[::-1])):
        try:
            check_frame_ids(bad, items)
            ok[name] = False
        except CachePolicyError:
            ok[name] = True
    src = b'X: Final[dict[str, str]] = {"a": "1"}\nY = {"b": "2"}\n'
    ok["pinned_dict_parse"] = pinned_dict(src, "X") == {"a": "1"} and pinned_dict(src, "Y") == {"b": "2"}
    # real slots (read-only): every pinned slot must re-derive its cache_key; a wrong spec / sha must not
    absent = []
    for tag in SLOT_SPECS:
        if not (slot_dir(CACHE_ROOT, SPLIT, tag) / "cache_meta.json").exists():
            absent.append(tag)  # not produced yet (reported, never counted as a pass)
            continue
        try:
            _, _, _, rep = open_slot(tag, allow_unfrozen=True)
            ok[f"real_{tag}"] = rep["ok"] and rep["n_frames"] == N_FRAMES
        except (CachePolicyError, FileNotFoundError) as exc:
            print(f"[train_cal_cache] {tag}: {exc}")
            ok[f"real_{tag}"] = False
    meta = json.loads((slot_dir(CACHE_ROOT, SPLIT, "flowclas_raw") / "cache_meta.json").read_text(encoding="utf-8"))
    k_ok, _ = expected_cache_key("flowclas_raw", meta["git_sha"], TRAIN_CAL_MANIFEST_SHA256)
    k_sam, _ = expected_cache_key("flowclas_official_sam", meta["git_sha"], TRAIN_CAL_MANIFEST_SHA256)
    k_man, _ = expected_cache_key("flowclas_raw", meta["git_sha"], "0" * 64)
    ok["key_binds_variant_and_manifest"] = k_ok == meta["cache_key"] and len({k_ok, k_sam, k_man}) == 3
    try:
        expected_cache_key("uem_dd_z1_bf16", meta["git_sha"], TRAIN_CAL_MANIFEST_SHA256)
        ok["unpinned_slot_refused"] = False
    except CachePolicyError:
        ok["unpinned_slot_refused"] = True
    if not FROZEN_MANIFEST.exists():
        try:
            locate_manifest()
            ok["unfrozen_refused_by_default"] = False
        except CachePolicyError:
            ok["unfrozen_refused_by_default"] = True
    good = all(ok.values())
    print(json.dumps({"train_cal_cache_self_test": "PASS" if good else "FAIL", "n_checks": len(ok),
                      "absent_slots": absent, **ok}, indent=2))
    return 0 if good else 1


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--allow-unfrozen", action="store_true", help="EXPLORE dry run on results/v2 (pre-freeze)")
    ap.add_argument("--verify-frames", action="store_true", help="re-hash every npz against frames.jsonl")
    ap.add_argument("--tags", nargs="*", default=None, help="slots to verify (default: all pinned)")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    reports = []
    for tag in (args.tags or SLOT_SPECS):
        _, _, _, rep = open_slot(tag, allow_unfrozen=args.allow_unfrozen, verify_frames=args.verify_frames)
        reports.append(rep)
    print(json.dumps(reports, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
