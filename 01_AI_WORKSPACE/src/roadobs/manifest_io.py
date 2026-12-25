"""Verified manifest + label reads shared by every evaluator / cache of V2-S2+ (audit #74 corr. 4).

Moved from ``scripts/v2_traincal_regime.py`` (audit #72 corr. 2, audit #73 P1) so that ``diag_v2_01`` (E05, the
kill-gate reference), ``coverage_at_k`` and the S2 evaluators (Tiny RGB Coverage@32, E28) all use ONE read of the
manifest whose SHA-256 is checked on the very bytes that are parsed, and labels decoded from SHA-verified bytes.

* ``read_manifest_verified(man_p, expected_sha256)`` -> (items doc, evaluator entries, SHA-256 of the bytes read).
  The entries (incl. ``seq_id`` = bootstrap blocks) follow ``smiyc_wrapper.load_manifest`` rules (``_entry`` +
  ``validate_manifest``) applied to the same parsed ``items``; each entry must carry its own item's ``image_id``.
* ``iter_entries_items(raw, entries)`` -> strict ``zip`` with an ``image_id`` check (no silent truncation).
* ``load_label_verified(item, remap, root)``: one read, ``label_sha256`` mandatory, the same bytes decoded with
  ``eval_uem_dd.load_label`` semantics (``decode_label_bytes``).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[2]


def _sw() -> Any:
    try:
        import smiyc_wrapper as sw
    except ImportError:
        sys.path.insert(0, str(WS / "eval"))
        import smiyc_wrapper as sw
    return sw


def read_manifest_verified(man_p: Path, expected_sha256: str | None = None) -> tuple[dict[str, Any], list[Any], str]:
    """Audit #73 (P1): ONE read of the manifest (``O_NOFOLLOW``, regular file) -> (items doc, evaluator entries, SHA-256
    of those bytes). The entries, incl. ``seq_id`` (bootstrap blocks), are built from the same parsed items with the
    ``smiyc_wrapper.load_manifest`` rules (``_entry`` + ``validate_manifest``; a mapping manifest uses ``items``), so no
    second read can change the grouping under unchanged reported hashes. ``expected_sha256`` (TRAIN-CAL pin / config)
    is checked on these bytes."""
    sw = _sw()
    from roadobs.cache_io import read_regular_bytes

    data = read_regular_bytes(man_p, "manifest")
    sha = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError(f"{man_p.name}: manifest SHA-256 {sha[:12]} != {expected_sha256[:12]} recorded before "
                         "evaluation")
    raw = json.loads(data.decode("utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("items"), list):
        raise ValueError(f"{man_p.name}: manifest without an items list")
    entries = sw.validate_manifest([sw._entry(x) for x in raw["items"]])
    for e, it in zip(entries, raw["items"], strict=True):
        if not isinstance(it, dict) or e.image_id != it.get("image_id"):
            raise ValueError(f"{man_p.name}: entry {e.image_id!r} is not the item's own image_id")
    return raw, entries, sha


def iter_entries_items(raw: dict[str, Any], entries: list[Any]) -> Iterator[tuple[Any, dict[str, Any]]]:
    """``zip(entries, raw["items"], strict=True)`` + per-pair ``image_id`` equality (audit #74 corr. 4)."""
    for e, it in zip(entries, raw["items"], strict=True):
        if not isinstance(it, dict) or e.image_id != it.get("image_id"):
            raise ValueError(f"entry {e.image_id!r} paired with item {it.get('image_id') if isinstance(it, dict) else it!r}")
        yield e, it


def decode_label_bytes(data: bytes, remap: dict[str, int], name: str = "label") -> np.ndarray:
    """``eval_uem_dd.load_label`` semantics (cv2 ``IMREAD_UNCHANGED``, first channel, uint8, ``label_remap`` LUT) applied
    to bytes already read and SHA-verified (audit #72 corr. 2); bit-exact vs ``load_label`` (``_audit72_checks``)."""
    import cv2

    raw = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"could not decode label {name}")
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    arr = raw.astype(np.uint8, copy=False)
    if remap:
        lut = np.arange(256, dtype=np.uint8)
        for k, v in remap.items():
            lut[int(k)] = int(v)
        return lut[arr]
    return arr.copy()


def load_label_verified(item: dict[str, Any], remap: dict[str, int], root: Path = WS) -> np.ndarray:
    """Audit #72 corr. 2 (P1): the label is read ONCE; its SHA-256 is checked against the manifest's ``label_sha256``
    (mandatory) and the very same bytes are decoded. No re-open of the path after the hash."""
    exp = item.get("label_sha256")
    if not isinstance(exp, str) or not re.fullmatch(r"[0-9a-f]{64}", exp):
        raise ValueError(f"manifest item {item.get('image_id')!r} has no label_sha256: unverified labels refused")
    lbl_p = root / item["label"]
    data = lbl_p.read_bytes()
    if hashlib.sha256(data).hexdigest() != exp:
        raise ValueError(f"label sha mismatch on {item.get('image_id')}")
    return decode_label_bytes(data, remap, str(lbl_p))
