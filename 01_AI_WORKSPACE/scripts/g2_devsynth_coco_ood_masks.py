#!/usr/bin/env python3
"""G2 / D2a data prep: COCO **val2017** OoD-proxy masks (``ood_seg_val2017``) by the exact Meta-OoD procedure.

Why: PREREG §0 requires DEV-synth = Cityscapes val + COCO pastes **disjoint from TRAIN**. UEM D-D was trained on
pastes from COCO **train2017** (``third_party/UEM-likelihood-ratio/datamodules/datasets/coco.py:151-179``,
``COCOPastable(split="train")`` reading ``annotations/ood_seg_train2017/*.png``). DEV-synth therefore pastes from
val2017 (image-disjoint from train2017 by construction). Class overlap is NOT avoided: UEM saw the same COCO
categories as pasted obstacles during training (audit iter #14, obs. 1; a declared limitation for AMD-PREREG-D2-03).

Provenance chain of the masks UEM was trained on (all pinned, fetched read-only, never vendored: Meta-OoD has no
license file, GitHub ``/license`` returns 404):

1. UEM ``coco.py:1-3`` - "Adapted from tianyu0207/PEBAL code/dataset/data_loader.py".
2. PEBAL @ ``0293bee7`` ``docs/installation.md:44-54`` - "please follow Meta-OoD ... This script
   [preparation/prepare_coco_segmentation.py] generates binary segmentation masks for COCO images not containing
   any instances that could also be assigned to one of the Cityscapes (train-)classes".
3. Meta-OoD @ ``8657a5e7`` ``preparation/prepare_coco_segmentation.py`` (sha256 ``8eeb14b7...``) and the
   constants of its ``src/dataset/coco.py`` class ``COCO`` (sha256 ``98347e2b...``): ``train_id_in = 0``,
   ``train_id_out = 254``, ``min_image_size = 480`` (identical to UEM ``COCOPastable`` and PEBAL ``COCO``).

The procedure (ported 1:1; the ONLY change is ``split = "val"`` instead of the hard-coded ``"train"``):

* drop every image that contains >= 1 instance (crowd included) of the 8 excluded classes
  ``person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign``;
* keep images whose annotated ``height`` and ``width`` are both ``>= 480``;
* mask = ``max_j annToMask(ann_j) * 254`` over ALL annotations of the image (``iscrowd=None``), background 0,
  uint8 PNG ``{image_id:012d}.png``. Images without annotations give an all-zero mask (saved, as upstream does).

Sub-commands (CPU only, no model, no GPU, no Forge run: this is source data, not a measurement):

* ``fetch-upstream --out DIR``  download the two pinned upstream files into a NEW empty DIR and check sha256.
* ``build``                     write ``data/COCO/annotations/ood_seg_val2017/`` + a provenance JSON.
* ``verify-upstream``           (a) AST-check that the upstream exclusion list / constants / split / ``iscrowd``
                                equal ours; (b) run the UNMODIFIED upstream script (stub ``config`` + stub ``COCO``
                                whose constants are read from the upstream source by AST, temp root whose
                                ``train2017`` symlinks to val2017) and require byte-identical PNGs, file for file.

Environment (the project ``.venv`` is left untouched; pycocotools is only needed here)::

    uv run --isolated --no-project --python 3.12 --with pycocotools==2.0.11 --with numpy==2.5.4 \
        --with pillow==13.0.0 python -I scripts/g2_devsynth_coco_ood_masks.py build
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[1]

# ---- pinned upstream (read-only reference; never executed outside verify-upstream's temp harness) ----
METAOOD_REPO = "https://github.com/robin-chan/meta-ood"
METAOOD_COMMIT = "8657a5e748803998351caa23d44bb95a40b6e32f"
PEBAL_REPO = "https://github.com/tianyu0207/PEBAL"
PEBAL_COMMIT = "0293bee7b91d4bcaf892c0d987a62e6918df6e23"
UPSTREAM_FILES = {
    "preparation/prepare_coco_segmentation.py": "8eeb14b77959284b3ae89198402c22e984e87486e98e489d07a41eda13027faf",
    "src/dataset/coco.py": "98347e2bbd69c8f372f37c908f725abdf4a41b756c316f8a3cc90173d174e5c8",
}
PEBAL_INSTALLATION_MD_SHA256 = "8fd2d40620c9a7a0f926e4e3c0f1e254e04b6a38d5c9c9b885dbde3a59de47e4"

# ---- the procedure's constants (verify-upstream asserts equality with the upstream source) ----
EXCLUDE_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light", "stop sign"]
ID_IN = 0
ID_OUT = 254
MIN_SIZE = 480
YEAR = 2017

# ---- local inputs (iter #14, official images.cocodataset.org, md5 = public values) ----
COCO_ROOT = WS / "data" / "COCO"
INSTANCES_VAL2017_SHA256 = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
VAL2017_TREE_SHA256 = "4139c13607c7470210971b49a57f8c476537ec68110819fee22553673fa7ef1b"
N_VAL2017 = 5000
PROVENANCE_JSON = WS / "results" / "g2" / "d2a" / "coco_ood_seg_val2017_provenance.json"
NAME_RE = re.compile(r"^\d{12}\.(jpg|png)$")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_sha256(parent: Path, sub: str) -> tuple[str, int]:
    """sha256 of the sorted ``sha256sum`` lines ``"<hex>  <sub>/<name>\\n"`` (== ``cd parent && find sub -type f |
    sort | xargs sha256sum | sha256sum``, the convention of the val2017 hash in iter #14)."""
    d = parent / sub
    names = sorted(n for n in os.listdir(d) if (d / n).is_file())
    h = hashlib.sha256()
    for n in names:
        h.update(f"{sha256_file(d / n)}  {sub}/{n}\n".encode())
    return h.hexdigest(), len(names)


def script_sha256() -> str:
    return sha256_file(Path(__file__).resolve())


# ------------------------------------------------------------------------------------------------ fetch
def cmd_fetch_upstream(a: argparse.Namespace) -> int:
    out = Path(a.out).resolve()
    if out.exists() and any(out.iterdir()):
        print(f"[fetch] refusing: {out} exists and is not empty (untrusted downloads go to a NEW empty dir)")
        return 2
    ok = True
    for rel, want in UPSTREAM_FILES.items():
        url = f"https://raw.githubusercontent.com/robin-chan/meta-ood/{METAOOD_COMMIT}/{rel}"
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=30) as r:
            dst.write_bytes(r.read())
        got = sha256_file(dst)
        ok &= got == want
        print(f"[fetch] {rel}: sha256 {got} {'OK' if got == want else 'MISMATCH (want ' + want + ')'}")
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ build
def check_inputs(coco_root: Path, split: str) -> dict[str, Any]:
    ann = coco_root / "annotations" / f"instances_{split}{YEAR}.json"
    img_dir_name = f"{split}{YEAR}"
    ann_sha = sha256_file(ann)
    tree, n = tree_sha256(coco_root, img_dir_name)
    info = {"annotation_file": str(ann.relative_to(WS)), "annotation_sha256": ann_sha,
            "images_dir": str((coco_root / img_dir_name).relative_to(WS)), "images_tree_sha256": tree, "n_images": n}
    if split == "val":
        assert ann_sha == INSTANCES_VAL2017_SHA256, f"instances_val2017.json sha {ann_sha} != pinned"
        assert tree == VAL2017_TREE_SHA256 and n == N_VAL2017, f"val2017 tree {tree} / {n} != pinned"
    return info


def build_masks(coco_root: Path, split: str, out_dir: Path) -> dict[str, Any]:
    import numpy as np
    from PIL import Image
    from pycocotools.coco import COCO as coco_tools

    ann_file = coco_root / "annotations" / f"instances_{split}{YEAR}.json"
    images_dir = coco_root / f"{split}{YEAR}"
    tools = coco_tools(str(ann_file))

    exclude_cat_ids = tools.getCatIds(catNms=EXCLUDE_CLASSES)
    assert len(exclude_cat_ids) == len(EXCLUDE_CLASSES), exclude_cat_ids
    exclude_img_ids: set[int] = set()
    for cid in exclude_cat_ids:
        exclude_img_ids.update(tools.getImgIds(catIds=cid))

    listing = sorted(os.listdir(images_dir))
    assert all(NAME_RE.match(n) and n.endswith(".jpg") for n in listing), "unexpected file in images dir"
    all_ids = [int(n[:-4]) for n in listing]
    img_ids = [i for i in all_ids if i not in exclude_img_ids]

    out_dir.mkdir(parents=True, exist_ok=False)
    per_mask: list[dict[str, Any]] = []
    n_small = 0
    for img_id in img_ids:
        img = tools.loadImgs(img_id)[0]
        h, w = img["height"], img["width"]
        if not (h >= MIN_SIZE and w >= MIN_SIZE):
            n_small += 1
            continue
        anns = tools.loadAnns(tools.getAnnIds(imgIds=img["id"], iscrowd=None))
        mask = np.ones((h, w), dtype="uint8") * ID_IN
        for ann in anns:
            mask = np.maximum(tools.annToMask(ann) * ID_OUT, mask)
        name = f"{img_id:012d}.png"
        Image.fromarray(mask).save(out_dir / name)
        vals = set(np.unique(mask).tolist())
        assert vals <= {ID_IN, ID_OUT}, (name, vals)
        per_mask.append({"name": name, "h": h, "w": w, "n_anns": len(anns),
                         "n_crowd": int(sum(int(x.get("iscrowd", 0)) for x in anns)),
                         "ood_px": int((mask == ID_OUT).sum())})

    names_cat = {c["id"]: c["name"] for c in tools.loadCats(tools.getCatIds())}
    kept_ids = {int(m["name"][:-4]) for m in per_mask}
    cat_img_counts = {names_cat[c]: len(set(tools.getImgIds(catIds=c)) & kept_ids) for c in sorted(names_cat)}
    return {
        "exclude_cat_ids": exclude_cat_ids,
        "n_listed": len(all_ids),
        "n_excluded_by_class": len(all_ids) - len(img_ids),
        "n_candidates": len(img_ids),
        "n_too_small": n_small,
        "n_masks": len(per_mask),
        "n_masks_empty": sum(1 for m in per_mask if m["ood_px"] == 0),
        "n_kept_with_excluded_class": len(kept_ids & exclude_img_ids),
        "kept_images_per_category": {k: v for k, v in cat_img_counts.items() if v},
        "per_mask": per_mask,
    }


def env_info() -> dict[str, str]:
    import numpy
    import PIL
    import pycocotools
    from importlib.metadata import version
    return {"python": platform.python_version(), "numpy": numpy.__version__, "pillow": PIL.__version__,
            "pycocotools": version("pycocotools"), "pycocotools_path": str(Path(pycocotools.__file__).parent)}


def cmd_build(a: argparse.Namespace) -> int:
    coco_root = Path(a.coco_root).resolve()
    out_dir = coco_root / "annotations" / f"ood_seg_{a.split}{YEAR}"
    if out_dir.exists():
        print(f"[build] refusing: {out_dir} exists (delete it explicitly to rebuild)")
        return 2
    t0 = time.time()
    inputs = check_inputs(coco_root, a.split)
    res = build_masks(coco_root, a.split, out_dir)
    tree, n = tree_sha256(out_dir.parent, out_dir.name)
    assert n == res["n_masks"]
    assert res["n_kept_with_excluded_class"] == 0
    prov = {
        "what": f"COCO {a.split}{YEAR} OoD-proxy masks (ood_seg_{a.split}{YEAR}) for G2-D2a DEV-synth",
        "script": "scripts/g2_devsynth_coco_ood_masks.py", "script_sha256": script_sha256(),
        "upstream": {"metaood_repo": METAOOD_REPO, "metaood_commit": METAOOD_COMMIT, "files_sha256": UPSTREAM_FILES,
                     "pebal_repo": PEBAL_REPO, "pebal_commit": PEBAL_COMMIT,
                     "pebal_installation_md_sha256": PEBAL_INSTALLATION_MD_SHA256,
                     "only_change": 'split = "%s" (upstream hard-codes "train")' % a.split},
        "constants": {"exclude_classes": EXCLUDE_CLASSES, "id_in": ID_IN, "id_out": ID_OUT, "min_size": MIN_SIZE},
        "env": env_info(), "inputs": inputs,
        "output": {"dir": str(out_dir.relative_to(WS)), "tree_sha256": tree, "n_files": n},
        **{k: v for k, v in res.items() if k != "per_mask"},
        "seconds": round(time.time() - t0, 1),
        "per_mask": res["per_mask"],
    }
    PROVENANCE_JSON.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE_JSON.write_text(json.dumps(prov, indent=1) + "\n")
    summary = {k: prov[k] for k in ("n_listed", "n_excluded_by_class", "n_candidates", "n_too_small", "n_masks",
                                     "n_masks_empty", "seconds")}
    print(json.dumps({"output": prov["output"], **summary}, indent=1))
    print(f"[build] provenance -> {PROVENANCE_JSON.relative_to(WS)} sha256 {sha256_file(PROVENANCE_JSON)}")
    return 0


# ------------------------------------------------------------------------------------------------ verify
def _literal_assign(tree: ast.AST, name: str) -> Any:
    hits = [n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
    assert len(hits) == 1, f"{name}: {len(hits)} assignments"
    return ast.literal_eval(hits[0])


def upstream_constants(up: Path) -> dict[str, Any]:
    for rel, want in UPSTREAM_FILES.items():
        got = sha256_file(up / rel)
        assert got == want, f"upstream {rel} sha256 {got} != pinned {want}"
    prep = ast.parse((up / "preparation/prepare_coco_segmentation.py").read_text())
    cls = [n for n in ast.walk(ast.parse((up / "src/dataset/coco.py").read_text()))
           if isinstance(n, ast.ClassDef) and n.name == "COCO"]
    assert len(cls) == 1
    consts = {t.id: ast.literal_eval(s.value) for s in cls[0].body if isinstance(s, ast.Assign)
              for t in s.targets if isinstance(t, ast.Name)}
    crowd = [kw for n in ast.walk(prep) if isinstance(n, ast.Call) for kw in n.keywords if kw.arg == "iscrowd"]
    return {"exclude_classes": _literal_assign(prep, "exclude_classes"), "split": _literal_assign(prep, "split"),
            "year": _literal_assign(prep, "year"), "iscrowd": [ast.literal_eval(k.value) for k in crowd],
            "train_id_in": consts["train_id_in"], "train_id_out": consts["train_id_out"],
            "min_image_size": consts["min_image_size"]}


def cmd_verify_upstream(a: argparse.Namespace) -> int:
    up = Path(a.upstream_dir).resolve()
    coco_root = Path(a.coco_root).resolve()
    ours = coco_root / "annotations" / f"ood_seg_val{YEAR}"
    c = upstream_constants(up)
    checks = {
        "exclude_classes": c["exclude_classes"] == EXCLUDE_CLASSES,
        "split_upstream_is_train": c["split"] == "train",
        "year": c["year"] == YEAR,
        "iscrowd_None_only": c["iscrowd"] == [None],
        "id_in": c["train_id_in"] == ID_IN, "id_out": c["train_id_out"] == ID_OUT,
        "min_size": c["min_image_size"] == MIN_SIZE,
    }
    print(f"[verify] upstream constants: {json.dumps(c)}")
    print(f"[verify] constant checks: {checks}")
    if not all(checks.values()):
        return 1

    with tempfile.TemporaryDirectory(prefix="metaood_harness_") as td:
        td = Path(td)
        h = td / "harness"
        (h / "preparation").mkdir(parents=True)
        (h / "src" / "dataset").mkdir(parents=True)
        shutil.copy2(up / "preparation/prepare_coco_segmentation.py", h / "preparation/prepare_coco_segmentation.py")
        assert sha256_file(h / "preparation/prepare_coco_segmentation.py") == \
            UPSTREAM_FILES["preparation/prepare_coco_segmentation.py"]
        root = td / "coco_root"
        (root / "annotations").mkdir(parents=True)
        # upstream hard-codes split "train": feed it val2017 under the train2017 names (read-only symlinks).
        (root / "train2017").symlink_to(coco_root / "val2017", target_is_directory=True)
        (root / "annotations" / "instances_train2017.json").symlink_to(
            coco_root / "annotations" / "instances_val2017.json")
        (h / "config.py").write_text(f"class cs_coco_roots:\n    coco_root = {str(root)!r}\n")
        (h / "src" / "__init__.py").write_text("")
        (h / "src" / "dataset" / "__init__.py").write_text("")
        (h / "src" / "dataset" / "coco.py").write_text(
            "class COCO:\n"
            f"    train_id_in = {c['train_id_in']!r}\n"
            f"    train_id_out = {c['train_id_out']!r}\n"
            f"    min_image_size = {c['min_image_size']!r}\n")
        t0 = time.time()
        # -E -s (not -I): upstream needs sys.path[0] = its own dir (it appends the parent to import config/src).
        p = subprocess.run([sys.executable, "-E", "-s", "preparation/prepare_coco_segmentation.py"], cwd=h,
                           capture_output=True, text=True)
        tail = p.stdout.strip().splitlines()[-3:] if p.stdout else []
        print(f"[verify] upstream exit {p.returncode} in {time.time() - t0:.1f}s; tail: {tail}")
        if p.returncode != 0:
            print(p.stderr[-2000:])
            return 1
        theirs = root / "annotations" / "ood_seg_train2017"
        a_names = sorted(os.listdir(ours))
        b_names = sorted(os.listdir(theirs))
        same_names = a_names == b_names
        n_bytes_eq = sum(1 for n in a_names
                         if (ours / n).read_bytes() == (theirs / n).read_bytes()) if same_names else 0
        t_ours, _ = tree_sha256(ours.parent, ours.name)
        res = {"n_ours": len(a_names), "n_upstream": len(b_names), "same_file_set": same_names,
               "n_byte_identical": n_bytes_eq, "ours_tree_sha256": t_ours,
               "upstream_content_sha256_equal": same_names and n_bytes_eq == len(a_names)}
    ok = res["upstream_content_sha256_equal"]
    print(f"[verify] {json.dumps(res)}")
    print(f"[verify] {'PASS' if ok else 'FAIL'}: our ood_seg_val2017 == unmodified Meta-OoD @ {METAOOD_COMMIT[:7]}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch-upstream")
    f.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--coco-root", default=str(COCO_ROOT))
    b.add_argument("--split", default="val", choices=["val"])
    v = sub.add_parser("verify-upstream")
    v.add_argument("--upstream-dir", required=True)
    v.add_argument("--coco-root", default=str(COCO_ROOT))
    a = ap.parse_args()
    return {"fetch-upstream": cmd_fetch_upstream, "build": cmd_build, "verify-upstream": cmd_verify_upstream}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
