#!/usr/bin/env python3
"""PREREG_V2 §4 dual-regime evaluation: (a) official SMIYC best-pixel-F1 + (b) operational frozen TRAIN-CAL thresh_p.

Pre-registered specification (committed BEFORE any CONFIRM read; audit #65–#69)
-------------------------------------------------------------------------------
1. **Threshold selection criterion:** ``frozen_thresh_p`` is the official SMIYC best pixel-F1 threshold
   (``eval/smiyc_wrapper.py``, ``track="obstacle"``, ``cast_fp16=True``, 768 dynamic percentile bins) computed
   strictly on frozen ``manifests/train_cal_v1.manifest.json`` (295 frames, SHA-256 ``d3e0f272…``, DEC-010).
   Zero parameters or thresholds are fitted on ``DEV-synth``, ``RA-60``, ``LaF-229``, ``SMIYC-OT-val-30``,
   ``SMIYC-AT-val-10``, ``HOLDOUT`` or ``SOS``.
2. **Expert score variants & E05 Fisher definition:**
   - ``uem``: upstream ``uem_dd_z1_fp32`` (``llr``) on ``TRAIN-CAL-v1`` (``V2-10``, ``ijfrtjgw``) and on all
     ``CONFIRM`` splits (``LaF-229``, ``SMIYC-OT-val-30``, ``SMIYC-AT-val-10``) + ``RA-60`` — exact fp32 parity.
   - ``e02_flowclas_raw``: ``FlowCLAS`` F-raw (``flowclas_raw`` on ``TRAIN-CAL-v1`` / ``DEV-synth-v1``,
     ``flowclas_official_sam[score_raw]`` on ``RA-60`` / ``CONFIRM``).
   - ``e03_flowclas_sam``: ``FlowCLAS`` F-official + SAM 2.1 (``flowclas_official_sam[score_sam]``).
   - ``e05_fisher``: 0-parameter Fisher fusion ``S(v) = -log q_U(v) - log q_F(v)`` over predicted hole-filled road
     ``R`` (lower-half fallback if ``|R| < 1000``), using **``uem`` (``uem_dd_z1_fp32[llr]``) + ``E02``
     (``flowclas_raw[score_raw]``)** — identical to ``diag_v2_01.py`` and ``PREREG_V2 §2.2 + §3 slot 3``.
   - ``uem_tf32`` & ``e05_fisher_tf32``: EXPLORE-only informative transfer controls for ``DEV-synth-v1``
     (which is cached with ``uem_dd_z1_tf32_wb9_naive``); refused on ``CONFIRM``.
3. **Seen-source calibration disclosure:** ``TRAIN-CAL-v1`` derives from ``Cityscapes train`` (``cologne``,
   ``tubingen``) + ``COCO train2017``, disjoint from ``TRAIN-FIT`` / ``TRAIN-VAL`` / ``DEV-synth-v1``, but sharing
   source distributions with upstream ``UEM D-D`` and ``FlowCLAS`` pretraining. Baseline regime (b) thresholds are
   therefore calibrated on upstream-seen source distributions and accompanied by the disjoint ``DEV-synth-v1``
   (``Cityscapes val`` + ``COCO val2017``) transfer control.
4. **Frozen cache enforcement:** All ``TRAIN-CAL-v1`` reads go exclusively through ``roadobs.train_cal_cache.open_slot``
   with ``allow_unfrozen=False`` (no ``--allow-unfrozen`` escape hatch). The script asserts:
   ``manifest == "manifests/train_cal_v1.manifest.json"``, ``manifest_frozen is True``, ``verify_frames is True``,
   ``pinned is True``, ``npz_rehashed == 295``, ``n_evaluated == 295``. Every frame read verifies SHA-256 via
   ``read_cached_frame(..., verify_sha=True)`` and logs ``n_npz_sha_verified_at_read`` from
   ``cache_io.npz_sha_verified_count()``.
5. **Governance:** Refuses any FINAL split/path/alias (HOLDOUT, SOS, Street Obstacle Sequences, S.O.S., FS-LaF,
   LaF-NoKnown). For any CONFIRM split, enforces prospective registration in ``configs/method/v2_confirm_registry.json``
   via ``roadobs.governance.require_registered``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[1]
# audit #71 corr. 3 (P2): SHA-256 of the script bytes this process runs, captured at import (python -B re-reads no
# pyc); _prov_record refuses an evaluation if the file changed since import, so the Forge script_sha256 is the code
# that computed the numbers, not the file on disk at upload time.
SCRIPT_SHA256_AT_IMPORT = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
TF32_METHODS = ("uem_tf32", "e05_fisher_tf32")
TF32_CONTROL_SPLITS = ("DEV-synth-v1",)  # audit #71 corr. 1: the only split whose UEM target cache is TF32
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

TRAINCAL_DONOR_TRACE = "results/v2/train_cal_v1_donor_trace.json"

# Audit #70 corr. 1 (P1, Claude iter #71): regime (b) evaluates ONLY against the frozen DEC-010 calibration bundle
# committed in 1496629 (produced by this script at f2c118b, before any CONFIRM read). Any other calibration JSON (a
# re-run, a hand edit, a single-method dict, a custom cache) is refused by SHA-256 before any cache/label is read.
FROZEN_CALIBRATION = "configs/method/traincal_thresholds_v1.json"
FROZEN_CALIBRATION_SHA256 = "b6f06fe2be572ff0160a116b0160a2dbc65ef6a2fe8e6115d22fdde43f5ebd3f"
CALIBRATION_SCRIPT_COMMIT = "f2c118becda36654d227cec77136543ccda6fbe3"
CALIBRATION_SCRIPT_SHA256 = "e58ad00ff2b492052375c2c547d33602eef9d1f64d37986013cd817afe83d64c"
BUNDLE_SCHEMA = "roadobs.traincal_calibration_bundle/v2"
CALIBRATION_SCHEMA = "roadobs.traincal_regime_b_calibration/v2"
TRAINCAL_MANIFEST_REL = "manifests/train_cal_v1.manifest.json"
TRAINCAL_PINS_REL = "manifests/train_cal_v1_slot_pins.json"


class CalibrationError(ValueError):
    """A regime (b) calibration whose origin, SHA-256, DEC-010 slot pins or threshold do not conform."""

VALIDITY_DISCLOSURE = (
    "TRAIN-CAL-v1 derives from Cityscapes train (cologne, tubingen) + COCO train2017, disjoint from TRAIN-FIT, "
    "TRAIN-VAL and DEV-synth-v1, but sharing source datasets with upstream UEM D-D and FlowCLAS pretraining. "
    "Baseline regime (b) thresholds are therefore calibrated on upstream-seen distributions and reported alongside "
    "the disjoint DEV-synth-v1 (Cityscapes val + COCO val2017) transfer control."
)
THRESHOLD_RULE = (
    "Official SMIYC best pixel-F1 threshold (eval/smiyc_wrapper.py, track=obstacle, cast_fp16=True, 768 percentile bins) "
    "computed strictly on frozen manifests/train_cal_v1.manifest.json (295 frames, DEC-010)."
)
E05_FISHER_SPEC = (
    "S(v) = -log q_U(v) - log q_F(v) over UEM predicted hole-filled road R (lower-half fallback if |R| < 1000 px), "
    "combining UEM fp32 llr + FlowCLAS E02 score_raw (PREREG_V2 §2.2 + §3 slot 3)."
)
# audit #70 (Gemini corr. 1 root cause, fixed in Claude's scripts/): the TF32 control declared "UEM fp32 llr"
# (hyzhvru2). e05_fisher_tf32 now states its real UEM precision; "uem"/"e05_fisher" are refused on DEV-synth-v1,
# which has no fp32 UEM cache (they silently read uem_dd_z1_tf32_wb9_naive before).
E05_FISHER_TF32_SPEC = (
    "S(v) = -log q_U(v) - log q_F(v) over UEM predicted hole-filled road R (lower-half fallback if |R| < 1000 px), "
    "combining UEM TF32 llr (uem_dd_z1_tf32_wb9_naive, EXPLORE transfer control) + FlowCLAS E02 score_raw."
)


def _e05_spec(method: str) -> str | None:
    if method == "e05_fisher_tf32":
        return E05_FISHER_TF32_SPEC
    return E05_FISHER_SPEC if "fisher" in method else None

# Known target splits -> manifest, track, and cache tags per expert family. TRAIN-CAL-v1 is NOT a target (audit #70
# corr. 1): it is read only by ``calibrate`` through ``train_cal_cache.open_slot`` (DEC-010 pins, npz re-hash).
SPLIT_SPECS: dict[str, dict[str, str]] = {
    "DEV-synth-v1": {
        "manifest": "manifests/dev_synth_v1.json",
        "track": "obstacle",
        "uem_fp32_tag": "",  # no fp32 UEM cache on DEV-synth-v1: "uem"/"e05_fisher" refused (check_eval_target)
        "uem_tf32_tag": "uem_dd_z1_tf32_wb9_naive",
        "flowclas_raw_tag": "flowclas_raw",
        "flowclas_sam_tag": "flowclas_official_sam",
    },
    "RA-classic-60": {
        "manifest": "manifests/road_anomaly_60.json",
        "track": "anomaly",
        "uem_fp32_tag": "uem_dd_z1_fp32",
        "uem_tf32_tag": "uem_dd_z1_fp32",
        "flowclas_raw_tag": "flowclas_official_sam",
        "flowclas_sam_tag": "flowclas_official_sam",
    },
    "SMIYC-OT-val-30": {
        "manifest": "manifests/smiyc_ot_val_30.json",
        "track": "obstacle",
        "uem_fp32_tag": "uem_dd_z1_fp32",
        "uem_tf32_tag": "uem_dd_z1_fp32",
        "flowclas_raw_tag": "flowclas_official_sam",
        "flowclas_sam_tag": "flowclas_official_sam",
    },
    "SMIYC-AT-val-10": {
        "manifest": "manifests/smiyc_at_val_10.json",
        "track": "anomaly",
        "uem_fp32_tag": "uem_dd_z1_fp32",
        "uem_tf32_tag": "uem_dd_z1_fp32",
        "flowclas_raw_tag": "flowclas_official_sam",
        "flowclas_sam_tag": "flowclas_official_sam",
    },
    "LaF-train-G2-stride5-229": {
        "manifest": "manifests/laf_train_g2_stride5_229.json",
        "track": "obstacle",
        "uem_fp32_tag": "uem_dd_z1_fp32",
        "uem_tf32_tag": "uem_dd_z1_fp32",
        "flowclas_raw_tag": "flowclas_official_sam",
        "flowclas_sam_tag": "flowclas_official_sam",
    },
}

# audit #70 corr. 1: no "cache" method (it read TRAIN-CAL / target caches from an arbitrary --cache-dir, bypassing
# open_slot and the DEC-010 pins); every method maps to pinned TRAIN-CAL slots in _resolve_traincal_slots.
VALID_METHODS = ("uem", "uem_tf32", "e02_flowclas_raw", "e03_flowclas_sam", "e05_fisher", "e05_fisher_tf32")

# Audit #72 corr. 3 (P2): committed (cache_key, git_sha, frames_jsonl_sha256) of every target cache (EXPLORE + CONFIRM).
# The UEM precision is read from cache_meta and trusted only if the cache_key re-derives from it (uem_cache_preproc);
# pinning the key here closes the self-consistent rewrite (meta preproc edited + key recomputed) on EXPLORE targets
# too. CONFIRM values == the cache_pins of the prospective registry entries (1496629; checked by _audit72_checks).
TARGET_CACHE_PINS: dict[tuple[str, str], tuple[str, str, str]] = {
    ("DEV-synth-v1", "flowclas_official_sam"): ("5103425fe553417fc060585dbbaf96a47792e0ed6a32f1c0435af2d9e790b8d5",
                                                "c2649ad4b19c5c3883d91d2cbcc6a9129293314a",
                                                "f1bb96ca5a08bfb285fcb5a7b426f2e1381d75c266f0771e1ef7df8ab1861496"),
    ("DEV-synth-v1", "flowclas_raw"): ("ccf3871bf94e82042d1f165dad3bd025c63b08d92b26d952e47e0f82e0d12e40",
                                       "6d7b4510b0778fdff9f58c766fba3fa59d316153",
                                       "a00dced004c863ca1a0423ef159718fd9751df33a174885644cb046678b4062c"),
    ("DEV-synth-v1", "uem_dd_z1_tf32_wb9_naive"): ("a67f3b56d6e6896bde7ef0503a9be6a58e36c5a5248c77941769ca5f022913b0",
                                                   "f150047d448466f7adee919959087e90827e64e2",
                                                   "ff8b20febea0059469e2e88cec234ead80d95cd2150797f83386e5169b227c0e"),
    ("LaF-train-G2-stride5-229", "flowclas_official_sam"): (
        "ff6da3901735967ee683f87cb1232a528715360323ab0d7884431e8fa52d81ef", "47e83006b8e7e0cdc76f58f343d20d37502d93f6",
        "81742d1f360fb09bfb1098af07086b9b93cf24e1827cd9451a598b915db4effa"),
    ("LaF-train-G2-stride5-229", "uem_dd_z1_fp32"): (
        "b43a5447d0ee8761d1525a24c6c924556cadd8036cc9838a38ff706dadf9dac9", "fb261d83d1c114900ff5e928a12525606679e1a0",
        "4af9cb15b627674f113ab8c8a37679587cf89e2ad4d44bdbe0181f273eaf0c4c"),
    ("RA-classic-60", "flowclas_official_sam"): ("529b2605b5782b42625bddc2180340f1f1c06786a7a18df2ee7ed0df401d8778",
                                                 "266b9b2d1a4fc6bd1d5dc2640c59a318d459199f",
                                                 "ce5110b1bac9ed95a849ac2640fcac0ffc653fdecbf90e54e849be67551c6168"),
    ("RA-classic-60", "uem_dd_z1_fp32"): ("3c953e1c703ef44d5cf27921f842d1a79fb79cd632033ba6ac7fc45c9a98db46",
                                          "fb261d83d1c114900ff5e928a12525606679e1a0",
                                          "d8d79d09d94a582ad6f72babf10785a817597fdbdced79a365a79aec7168c2ba"),
    ("SMIYC-AT-val-10", "flowclas_official_sam"): ("4053cb4aaf896896b417e72a2107cc01e514f99c656bd4a1bdeab3818649411b",
                                                   "abaf111045f2af03733ddbbb7f919a78250597ec",
                                                   "34810cef48657b38c74707d04db1cdc46ebd4e1da32f0e2e8585cdfe0784c1c7"),
    ("SMIYC-AT-val-10", "uem_dd_z1_fp32"): ("4d2476e3668cee909d351994da9b19150ffdf8564f30717dd0f0277a370031d1",
                                            "fb261d83d1c114900ff5e928a12525606679e1a0",
                                            "742942283697a8e0598bf82a701e2cab5c350d179e1fc61641bed2c8ded45346"),
    ("SMIYC-OT-val-30", "flowclas_official_sam"): ("250e244abf41de622c236250b1cb48746bb58c5dd6bafd5d2f50940fd6ad2011",
                                                   "fb261d83d1c114900ff5e928a12525606679e1a0",
                                                   "46a548262ca8c15c676b74963f3ee912a0341bdf4d0a2abcccaaf73d7f633209"),
    ("SMIYC-OT-val-30", "uem_dd_z1_fp32"): ("42c439d269dea9b320793da7e7e6e7f428a234b2f0dd9d2406452a2626d8b0b0",
                                            "fb261d83d1c114900ff5e928a12525606679e1a0",
                                            "9afa66dbf5377386bba4d2221fef38e1154b60aae030c304407984bda2f12aba"),
}
BOOT_STATS = ("AP", "f1_mean", "recall_bin_50_256", "recall_bin_256_1024", "fp_per_frame")
N_BOOT, BOOT_SEED = 2000, 0
_EXTRA_FINAL_RE = re.compile(
    r"(street[\s._-]*obstacle[\s._-]*sequence|(^|[^a-z0-9])s\.o\.s\.?($|[^a-z0-9]))",
    re.IGNORECASE,
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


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


def load_label_verified(item: dict[str, Any], remap: dict[str, int]) -> np.ndarray:
    """Audit #72 corr. 2 (P1): the label is read ONCE; its SHA-256 is checked against the manifest's ``label_sha256``
    (mandatory: every item of the 6 target manifests and TRAIN-CAL carries it) and the very same bytes are decoded.
    No re-open of the path after the hash (the old code hashed the file, then ``cv2.imread`` re-read it)."""
    exp = item.get("label_sha256")
    if not isinstance(exp, str) or not re.fullmatch(r"[0-9a-f]{64}", exp):
        raise ValueError(f"manifest item {item.get('image_id')!r} has no label_sha256: unverified labels refused")
    lbl_p = WS / item["label"]
    data = lbl_p.read_bytes()
    if hashlib.sha256(data).hexdigest() != exp:
        raise ValueError(f"label sha mismatch on {item.get('image_id')}")
    return decode_label_bytes(data, remap, str(lbl_p))


def read_manifest_verified(man_p: Path, expected_sha256: str | None = None) -> tuple[dict[str, Any], list[Any], str]:
    """Audit #73 (P1): ONE read of the manifest (``O_NOFOLLOW``, regular file) -> (items doc, evaluator entries, SHA-256
    of those bytes). The entries, incl. ``seq_id`` (bootstrap blocks), are built from the same parsed items with the
    ``smiyc_wrapper.load_manifest`` rules (``_entry`` + ``validate_manifest``; a mapping manifest uses ``items``), so no
    second read can change the grouping under unchanged reported hashes. ``expected_sha256`` (TRAIN-CAL pin / config)
    is checked on these bytes."""
    import smiyc_wrapper as sw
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


def read_manifest_once(man_p: Path, expected_sha256: str) -> dict[str, Any]:
    """The manifest whose items (label paths + ``label_sha256``) drive the evaluation is parsed from the very bytes
    whose SHA-256 is checked against the value recorded in the config / pinned for TRAIN-CAL (audit #72)."""
    return read_manifest_verified(man_p, expected_sha256)[0]


def check_manifest_sha_concordance(read_sha: str, **others: Any) -> dict[str, str]:
    """Audit #73 (P1): the SHA-256 of the bytes the evaluation parsed must equal every SHA reported for the manifest
    (config, provenance captured before evaluation, governance identity, TRAIN-CAL pin, open_slot reports)."""
    bad = {k: str(v)[:12] for k, v in others.items() if v != read_sha}
    if bad:
        raise RuntimeError(f"manifest SHA-256 discordance: parsed bytes {read_sha[:12]} vs {bad}")
    return {"read": read_sha, **{k: str(v) for k, v in others.items()}}


def uem_cache_preproc(meta: dict[str, Any]) -> dict[str, Any]:
    """Audit #72 corr. 3 (P2): the UEM precision / preproc of a cache, taken from its own ``cache_meta.json`` and
    trusted only if the ``cache_key`` re-derives from those meta fields exactly as ``eval_uem_dd._uem_cache_writer``
    builds it (model, ckpt SHA-256, manifest SHA-256 of the file on disk, preproc, code SHA-256, channels, git_sha for
    schema v2). Independent of the directory name; for CONFIRM caches the key itself is pinned in the registry."""
    from roadobs.cache_io import SCHEMA_V1, SCHEMA_VERSION, CachePolicyError, compute_cache_key

    if meta.get("model") != "UEM-D-D":
        raise CachePolicyError(f"cache model {meta.get('model')!r} is not UEM-D-D")
    pre = meta.get("preproc")
    if not isinstance(pre, dict) or pre.get("precision") not in ("fp32", "tf32", "bf16"):
        raise CachePolicyError(f"UEM cache preproc.precision missing/unknown: {pre!r}")
    schema = meta.get("schema")
    if schema not in (SCHEMA_V1, SCHEMA_VERSION):
        raise CachePolicyError(f"UEM cache schema {schema!r} unsupported")
    man_rel = str(meta.get("manifest", ""))
    man_p = (WS / man_rel).resolve()
    if Path(man_rel).is_absolute() or not man_p.is_relative_to(WS) or not man_p.is_file():
        raise CachePolicyError(f"UEM cache manifest {man_rel!r} is not a file inside the workspace")
    try:
        key = compute_cache_key(model_name="UEM-D-D", ckpt_sha256=meta["ckpt_sha256"],
                                manifest_sha256=sha256_file(man_p), preproc_spec=pre,
                                runner_code_sha256=json.dumps(meta["code_sha256"], sort_keys=True),
                                extra={"channels": meta["channels"]},
                                git_sha=meta["git_sha"] if schema == SCHEMA_VERSION else None)
    except (KeyError, TypeError, ValueError) as exc:
        raise CachePolicyError(f"UEM cache meta lacks a cache_key field: {exc}") from exc
    if key != meta.get("cache_key"):
        raise CachePolicyError(f"UEM cache_key {str(meta.get('cache_key'))[:12]} does not re-derive from its meta "
                               f"(preproc {pre!r}; precision not bound to the key, refused)")
    return dict(pre)


def check_uem_preproc_matches_slot(pre: dict[str, Any], method: str, where: str) -> str:
    """The target UEM preproc (precision, fast path, window/stride, z) must equal the TRAIN-CAL slot's spec that the
    frozen threshold of ``method`` was calibrated on (``train_cal_cache.SLOT_SPECS``). Returns the precision."""
    from roadobs.train_cal_cache import SLOT_SPECS

    slots = _resolve_traincal_slots(method)
    tag = slots.get("primary", slots.get("uem"))[0]
    want = SLOT_SPECS[tag]["preproc"]
    if pre != want:
        raise CalibrationError(f"{where}: UEM preproc {pre!r} != TRAIN-CAL slot {tag!r} preproc {want!r} "
                               f"(precision mismatch refused)")
    return str(pre["precision"])


def check_target_allowed(split: str, manifest_path: Path | str | None = None,
                         manifest_doc: dict[str, Any] | None = None) -> None:
    """Refuse HOLDOUT, SOS, Street Obstacle Sequences, S.O.S., FS-LaF, LaF-NoKnown. ``manifest_doc`` (audit #73) = the
    items doc parsed from the verified bytes, checked instead of a re-read of the file."""
    from roadobs.cache_io import CachePolicyError, check_split_allowed

    check_split_allowed(split, manifest_path)
    texts = [str(split)]
    if manifest_doc is not None:
        texts += [str(manifest_doc[k]) for k in ("split", "name", "dataset", "source") if manifest_doc.get(k)]
    if manifest_path is not None:
        texts.append(str(manifest_path))
        mp = Path(manifest_path)
        if manifest_doc is None and mp.is_file() and mp.suffix == ".json":
            try:
                mj = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(mj, dict):
                    for k in ("split", "name", "dataset", "source"):
                        if mj.get(k):
                            texts.append(str(mj[k]))
            except (OSError, ValueError):
                pass
    for t in texts:
        if _EXTRA_FINAL_RE.search(t):
            raise CachePolicyError(f"FINAL-tier target refused (SOS alias): {t!r}")


def _resolve_traincal_slots(method: str) -> dict[str, tuple[str, str]]:
    """Return role -> (train_cal_cache slot tag, array key) for frozen TRAIN-CAL-v1."""
    if method == "uem":
        return {"primary": ("uem_dd_z1_fp32", "llr")}
    if method == "uem_tf32":
        return {"primary": ("uem_dd_z1_tf32_wb9_naive", "llr")}
    if method == "e02_flowclas_raw":
        return {"primary": ("flowclas_raw", "score_raw")}
    if method == "e03_flowclas_sam":
        return {"primary": ("flowclas_official_sam", "score_sam")}
    if method == "e05_fisher":
        return {"uem": ("uem_dd_z1_fp32", "llr"), "flowclas": ("flowclas_raw", "score_raw")}
    if method == "e05_fisher_tf32":
        return {"uem": ("uem_dd_z1_tf32_wb9_naive", "llr"), "flowclas": ("flowclas_raw", "score_raw")}
    raise ValueError(f"TRAIN-CAL pinned slot resolution unsupported for method={method!r}")


def _resolve_target_caches(split: str, method: str) -> dict[str, tuple[Path, str]]:
    """Return role -> (cache_dir, array_key) for the requested method on target ``split``."""
    from roadobs.cache_io import CACHE_ROOT, slot_dir

    spec = SPLIT_SPECS[split]
    root = WS / "cache" / "score_maps" / split
    out = _resolve_target_caches_raw(spec, root, method)
    # audit #72 corr. 3: every target slot through cache_io.slot_dir (safe components, symlinked split/tag refused)
    out = {r: (slot_dir(CACHE_ROOT, split, cdir.name), k) for r, (cdir, k) in out.items()}
    # audit #71 corr. 1 (P1): the UEM precision of the target cache must match the TRAIN-CAL slot the frozen threshold
    # was calibrated on (tf32 methods -> a *_tf32_* cache, fp32 methods -> a *_fp32 cache); RA-60 tf32 read fp32 maps.
    want = "tf32" if method in TF32_METHODS else "fp32"
    for role, (cdir, _key) in out.items():
        if role in ("uem", "primary") and method in ("uem", "e05_fisher", *TF32_METHODS) and want not in cdir.name:
            raise CalibrationError(f"{split!r}/{method!r}: UEM target cache {cdir.name!r} is not {want} while the "
                                   f"frozen threshold is the {want} TRAIN-CAL slot's (precision mismatch refused)")
    return out


def _resolve_target_caches_raw(spec: dict[str, str], root: Path, method: str) -> dict[str, tuple[Path, str]]:
    if method == "uem":
        return {"primary": (root / spec["uem_fp32_tag"], "llr")}
    if method == "uem_tf32":
        return {"primary": (root / spec["uem_tf32_tag"], "llr")}
    if method == "e02_flowclas_raw":
        return {"primary": (root / spec["flowclas_raw_tag"], "score_raw")}
    if method == "e03_flowclas_sam":
        return {"primary": (root / spec["flowclas_sam_tag"], "score_sam")}
    if method == "e05_fisher":
        return {
            "uem": (root / spec["uem_fp32_tag"], "llr"),
            "flowclas": (root / spec["flowclas_raw_tag"], "score_raw"),
        }
    if method == "e05_fisher_tf32":
        return {
            "uem": (root / spec["uem_tf32_tag"], "llr"),
            "flowclas": (root / spec["flowclas_raw_tag"], "score_raw"),
        }
    raise ValueError(f"unsupported method {method!r}")


def _cache_pin(cache_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Pin record of a target cache built from the meta returned by its single ``load_cache_meta`` read."""
    rel = str(cache_dir.relative_to(WS)) if cache_dir.is_relative_to(WS) else str(cache_dir)
    return {
        "dir": rel,
        "schema": meta["schema"],
        "cache_key": meta["cache_key"],
        "git_sha": meta["git_sha"],
        "frames_jsonl_sha256": meta["frames_jsonl_sha256"],
        "n_frames": int(meta["n_frames"]),
    }


def _load_target_caches(
    cache_spec: dict[str, tuple[Path, str]],
    manifest_path: Path,
    n_entries: int,
    split: str,
    *,
    method: str,
    _target_pins: dict[tuple[str, str], tuple[str, str, str]] = TARGET_CACHE_PINS,
) -> tuple[dict[str, tuple[Path, dict[str, dict[str, Any]], str]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Each target cache is read ONCE (``load_cache_meta``: meta + frames.jsonl hashed and parsed from the same bytes,
    audit #72 corr. 1); split / manifest / count and, for the UEM role, the preproc (precision bound to the cache_key,
    audit #72 corr. 3) are checked on that very meta. Returns (loaded, pins, uem_precision_verified)."""
    from roadobs.cache_io import CachePolicyError, load_cache_meta
    from roadobs.train_cal_cache import SPLIT as TC_SPLIT

    loaded: dict[str, tuple[Path, dict[str, dict[str, Any]], str]] = {}
    pins: dict[str, dict[str, Any]] = {}
    uem_checked: dict[str, Any] = {}
    tc_root = (WS / "cache" / "score_maps" / TC_SPLIT).resolve()
    uem_roles = ("primary",) if method in ("uem", "uem_tf32") else ("uem",) if method in (
        "e05_fisher", "e05_fisher_tf32") else ()
    for role, (cdir, key) in cache_spec.items():
        if cdir.resolve().is_relative_to(tc_root):
            raise CachePolicyError(f"{cdir}: TRAIN-CAL caches are read only via train_cal_cache.open_slot (audit #70)")
        tpin = _target_pins.get((split, cdir.name))
        if tpin is None:
            raise CachePolicyError(f"{split}/{cdir.name}: no committed TARGET_CACHE_PINS entry (audit #72 corr. 3)")
        meta, recs = load_cache_meta(cdir, expected_cache_key=tpin[0], expected_git_sha=tpin[1],
                                     expected_frames_sha256=tpin[2])
        if meta.get("split") != split or meta.get("manifest") != SPLIT_SPECS[split]["manifest"]:
            raise CachePolicyError(f"{cdir}: cache_meta split/manifest {meta.get('split')!r}/"
                                   f"{meta.get('manifest')!r} != target {split!r}/{SPLIT_SPECS[split]['manifest']!r}")
        if Path(meta["manifest"]).name != manifest_path.name or int(meta["n_frames"]) != n_entries:
            raise ValueError(
                f"cache {cdir} manifest/count mismatch: {meta['manifest']} ({meta['n_frames']}) "
                f"vs {manifest_path.name} ({n_entries})"
            )
        if role in uem_roles:
            pre = uem_cache_preproc(meta)
            prec = check_uem_preproc_matches_slot(pre, method, f"{split!r}/{method!r} target {cdir.name!r}")
            uem_checked = {"role": role, "dir": cdir.name, "precision": prec, "preproc": pre,
                           "cache_key": meta["cache_key"], "bound_by": "cache_key re-derived from cache_meta fields"}
        elif meta.get("model") == "UEM-D-D":
            raise CachePolicyError(f"{cdir}: UEM cache in non-UEM role {role!r} for {method!r}")
        pin = _cache_pin(cdir, meta)
        loaded[role] = (cdir, recs, key)
        pins[role] = {**pin, "score_key": key}
    if uem_roles and not uem_checked:
        raise CalibrationError(f"{split!r}/{method!r}: no UEM role verified")
    return loaded, pins, uem_checked


def _compute_score(
    method: str,
    image_id: str,
    loaded: dict[str, tuple[Path, dict[str, dict[str, Any]], str]],
) -> np.ndarray:
    from diag_v2_01 import fisher_score, road_reference
    from roadobs.cache_io import read_cached_frame

    if method in ("uem", "uem_tf32", "e02_flowclas_raw", "e03_flowclas_sam"):
        cdir, recs, key = loaded["primary"]
        arr = read_cached_frame(cdir, recs[image_id], verify_sha=True)[key]
        return arr.astype(np.float32)
    if method in ("e05_fisher", "e05_fisher_tf32"):
        udir, urecs, ukey = loaded["uem"]
        fdir, frecs, fkey = loaded["flowclas"]
        fu = read_cached_frame(udir, urecs[image_id], verify_sha=True)
        ff = read_cached_frame(fdir, frecs[image_id], verify_sha=True)
        if fu[ukey].shape != ff[fkey].shape:
            raise ValueError(f"{image_id}: shape mismatch {fu[ukey].shape} vs {ff[fkey].shape}")
        ref, _ = road_reference(fu["sem_argmax"])
        return fisher_score([fu[ukey].astype(np.float32), ff[fkey].astype(np.float32)], ref)
    raise ValueError(f"unsupported method {method!r}")


def _block_bootstrap_one(res: Any, stat: str, *, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, float]:
    import smiyc_wrapper as sw

    off = sw.load_official()
    blocks: dict[str, list[int]] = {}
    for i, f in enumerate(res.frames):
        blocks.setdefault(f.seq_id, []).append(i)
    bl = [np.asarray(v, dtype=np.int64) for v in blocks.values()]
    rng = np.random.default_rng(seed)
    vals = np.full(n_boot, np.nan)
    for r in range(n_boot):
        idx = np.concatenate([bl[k] for k in rng.integers(0, len(bl), size=len(bl))])
        vals[r] = sw.compute_statistic(stat, [res.frames[i] for i in idx], off)
    valid = vals[np.isfinite(vals)]
    if valid.size == 0:
        return {"lo": math.nan, "hi": math.nan, "n_valid": 0, "n_sequences": len(bl)}
    lo, hi = np.quantile(valid, [0.025, 0.975])
    return {"lo": float(lo), "hi": float(hi), "n_valid": int(valid.size), "n_sequences": len(bl)}


def _safe_paired_bootstrap(
    res_a: Any,
    res_b: Any,
    stat: str,
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    import smiyc_wrapper as sw

    try:
        b = sw.paired_block_bootstrap(res_a, res_b, stat, n_boot=n_boot, seed=seed)
        return {
            "value_a": b.value_a,
            "value_b": b.value_b,
            "delta": b.delta,
            "lo": b.ci_low,
            "hi": b.ci_high,
            "p_delta_le_0": b.p_delta_le_0,
            "n_valid": b.n_valid,
            "n_sequences": b.n_sequences,
        }
    except (ValueError, KeyError) as exc:
        return {"error": str(exc)[:200]}


def _frozen_slot_pins() -> dict[str, dict[str, str]]:
    """DEC-010 slot pins as frozen in ``manifests/`` (must equal the committed ``SLOT_PINS``: check_frozen_pins)."""
    from roadobs.train_cal_cache import SLOT_PINS, check_frozen_pins

    check_frozen_pins(WS / TRAINCAL_PINS_REL)
    slots = json.loads((WS / TRAINCAL_PINS_REL).read_text(encoding="utf-8"))["slots"]
    if slots != {t: dict(sorted(v.items())) for t, v in SLOT_PINS.items()}:
        raise CalibrationError(f"{TRAINCAL_PINS_REL} slots != train_cal_cache.SLOT_PINS")
    return slots


def check_slot_report(tag: str, rep: dict[str, Any], frozen_pins: dict[str, dict[str, str]]) -> None:
    """open_slot report must be the frozen, pinned, fully re-hashed DEC-010 slot with exactly the frozen pins."""
    from roadobs.train_cal_cache import N_FRAMES, TRAIN_CAL_MANIFEST_SHA256

    pin = frozen_pins.get(tag)
    want = {"tag": tag, "manifest": TRAINCAL_MANIFEST_REL, "manifest_frozen": True, "allow_unfrozen": False,
            "verify_frames": True, "pinned": True, "ok": True, "manifest_sha256": TRAIN_CAL_MANIFEST_SHA256,
            "n_frames": N_FRAMES, "npz_rehashed": N_FRAMES}
    bad = [k for k, v in want.items() if rep.get(k) != v or type(rep.get(k)) is not type(v)]
    if pin is None:
        bad.append("no DEC-010 pin")
    else:
        bad += [k for k in ("cache_key", "git_sha", "frames_jsonl_sha256") if rep.get(k) != pin[k]]
    if bad:
        raise CalibrationError(f"TRAIN-CAL slot {tag!r} open_slot report does not conform to DEC-010 ({bad})")


def validate_calibration_bundle(method: str, bundle: Any) -> dict[str, Any]:
    """Audit #70 corr. 1 (P1): content checks of a regime (b) calibration bundle for ``method``.

    Origin: bundle/method schema + DEC-010 + the producing script SHA (f2c118b, committed before any CONFIRM read);
    TRAIN-CAL-v1 frozen manifest (path + SHA-256 == pin == current file; freeze registered: verify_hashes + DEC
    section); per-role cache pins == the DEC-010 frozen slot pins (tag, dir, score key, cache_key, git_sha,
    frames_jsonl_sha256, 295 frames all re-hashed); n_evaluated == 295 and one verified npz read per frame and role.
    Threshold: finite float, == traincal_metrics.thresh_p, fp16 rounding consistent, not a fixed-threshold run."""
    from roadobs.train_cal_cache import N_FRAMES, SPLIT as TC_SPLIT, TRAIN_CAL_MANIFEST_SHA256
    from roadobs.train_cal_cache import check_freeze_registered

    if method not in VALID_METHODS:
        raise CalibrationError(f"method {method!r} has no DEC-010 pinned TRAIN-CAL slots")
    if not isinstance(bundle, dict) or bundle.get("schema") != BUNDLE_SCHEMA or not isinstance(bundle.get("methods"),
                                                                                                 dict):
        raise CalibrationError(f"calibration is not a {BUNDLE_SCHEMA} bundle (single-method dicts are refused)")
    if bundle.get("decision") != "DEC-010" or bundle.get("script_sha256") != CALIBRATION_SCRIPT_SHA256:
        raise CalibrationError(f"bundle decision/script_sha256 {bundle.get('decision')!r}/"
                               f"{str(bundle.get('script_sha256'))[:12]} != DEC-010/{CALIBRATION_SCRIPT_SHA256[:12]}")
    cal = bundle["methods"].get(method)
    if not isinstance(cal, dict):
        raise CalibrationError(f"bundle has no calibration for method {method!r}")
    want = {"schema": CALIBRATION_SCHEMA, "decision": "DEC-010", "method": method, "calibration_split": TC_SPLIT,
            "manifest": TRAINCAL_MANIFEST_REL, "manifest_sha256": TRAIN_CAL_MANIFEST_SHA256, "manifest_frozen": True,
            "track": "obstacle", "n_evaluated": N_FRAMES, "n_manifest": N_FRAMES}
    bad = [k for k, v in want.items() if cal.get(k) != v or type(cal.get(k)) is not type(v)]
    if bad:
        raise CalibrationError(f"{method}: calibration origin does not conform to DEC-010 ({bad})")
    if sha256_file(WS / TRAINCAL_MANIFEST_REL) != TRAIN_CAL_MANIFEST_SHA256:
        raise CalibrationError(f"{TRAINCAL_MANIFEST_REL} sha256 != DEC-010 pin")
    dec = check_freeze_registered(WS)
    if dec != "DEC-010":
        raise CalibrationError(f"TRAIN-CAL freeze registered under {dec!r}, expected DEC-010")
    frozen = _frozen_slot_pins()
    roles = _resolve_traincal_slots(method)
    pins = cal.get("cache_pins")
    if not isinstance(pins, dict) or set(pins) != set(roles):
        raise CalibrationError(f"{method}: cache_pins roles {sorted(pins) if isinstance(pins, dict) else pins!r} "
                               f"!= {sorted(roles)}")
    for role, (tag, key) in roles.items():
        p, fp = pins[role], frozen.get(tag)
        if fp is None:
            raise CalibrationError(f"{method}/{role}: slot {tag!r} has no DEC-010 pin")
        wantp = {"tag": tag, "dir": f"cache/score_maps/{TC_SPLIT}/{tag}", "score_key": key, "n_frames": N_FRAMES,
                 "npz_rehashed": N_FRAMES, "manifest_frozen": True, "pinned": True, **fp}
        badp = [k for k, v in wantp.items() if p.get(k) != v or type(p.get(k)) is not type(v)]
        if badp:
            raise CalibrationError(f"{method}/{role}: cache pin does not conform to DEC-010 slot {tag!r} ({badp})")
    if cal.get("n_npz_sha_verified_at_read") != N_FRAMES * len(roles):
        raise CalibrationError(f"{method}: n_npz_sha_verified_at_read {cal.get('n_npz_sha_verified_at_read')!r} != "
                               f"{N_FRAMES * len(roles)}")
    t = cal.get("frozen_thresh_p")
    tm = cal.get("traincal_metrics") if isinstance(cal.get("traincal_metrics"), dict) else {}
    if type(t) is not float or not math.isfinite(t):
        raise CalibrationError(f"{method}: frozen_thresh_p {t!r} is not a finite float")
    if tm.get("thresh_p") != t or tm.get("thresh_p_is_fixed") != 0.0:
        raise CalibrationError(f"{method}: frozen_thresh_p {t!r} != traincal_metrics.thresh_p "
                               f"{tm.get('thresh_p')!r} (or the TRAIN-CAL run used a fixed threshold)")
    if cal.get("frozen_thresh_p_fp16") != float(np.float16(t)):
        raise CalibrationError(f"{method}: frozen_thresh_p_fp16 {cal.get('frozen_thresh_p_fp16')!r} != fp16({t!r})")
    return {"method": method, "decision": dec, "frozen_thresh_p": t, "cache_pins_conform": True,
            "slots": {r: tag for r, (tag, _) in roles.items()}}


def load_frozen_calibration(method: str, calibration_path: Path | str, *,
                            _pinned_sha256: str = FROZEN_CALIBRATION_SHA256) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (method calibration, validation report) for the frozen DEC-010 bundle, else raise CalibrationError.

    The file's SHA-256 must equal ``FROZEN_CALIBRATION_SHA256`` (the bundle committed in 1496629), that SHA must be
    the committed ``configs/method/traincal_thresholds_v1.json`` at HEAD, and the producing script blob at f2c118b must
    hash to ``CALIBRATION_SCRIPT_SHA256``; then ``validate_calibration_bundle``. ``_pinned_sha256`` is a self-test
    hook (mutated /tmp copies); with it the git checks are skipped and the report says ``simulated``."""
    import subprocess

    p = Path(calibration_path).resolve()
    if not p.is_file():
        raise CalibrationError(f"calibration file {calibration_path} does not exist")
    # audit #71 corr. 2 (P1): ONE read; the SHA-256 is computed on, and the JSON parsed from, the same bytes (a file
    # rewritten between the hash and the parse was accepted with a changed threshold)
    data = p.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != _pinned_sha256:
        raise CalibrationError(f"calibration sha256 {got[:12]} != frozen DEC-010 bundle {FROZEN_CALIBRATION} "
                               f"{_pinned_sha256[:12]}: only the committed frozen thresholds are accepted")
    real = _pinned_sha256 == FROZEN_CALIBRATION_SHA256
    if real:
        for rev, rel, want in (("HEAD", FROZEN_CALIBRATION, FROZEN_CALIBRATION_SHA256),
                               (CALIBRATION_SCRIPT_COMMIT, "scripts/v2_traincal_regime.py", CALIBRATION_SCRIPT_SHA256)):
            r = subprocess.run(["git", "-C", str(WS), "show", f"{rev}:./{rel}"], capture_output=True, timeout=60)
            if r.returncode != 0 or hashlib.sha256(r.stdout).hexdigest() != want:
                raise CalibrationError(f"git {rev[:8]}:{rel} missing or sha256 != {want[:12]}")
    bundle = json.loads(data.decode("utf-8"))
    rep = validate_calibration_bundle(method, bundle)
    rep.update({"calibration_file": str(p.relative_to(WS)) if p.is_relative_to(WS) else str(p),
                "calibration_sha256": got, "frozen_bundle": FROZEN_CALIBRATION if real else "simulated",
                "calibration_script_commit": CALIBRATION_SCRIPT_COMMIT})
    return bundle["methods"][method], rep


def preflight_provenance(method: str, manifest_path: Path, *, require_clean: bool, clean_wait_min: float = 5.0,
                         ckpts: dict[str, Path] | None = None) -> Any:
    """Audit #70 corr. 2 (P1): full ``verify_hashes`` (eval/ + manifests/) and git provenance captured BEFORE any
    score map / label is read. Refuses a failed verification; with ``require_clean`` (stage=exp upload requested)
    waits up to ``clean_wait_min`` for a clean tree and refuses a dirty one, so the Forge ``git_sha`` is the commit
    the numbers were computed at (not the upload HEAD)."""
    from roadobs.tracking import collect_provenance

    if require_clean:
        from diag_v2_01 import _wait_clean_tree

        _wait_clean_tree(clean_wait_min)
    prov = collect_provenance(ckpt_paths=_method_ckpts(method) if ckpts is None else ckpts, manifest_path=manifest_path)
    if not prov.hashes_verified:
        raise RuntimeError(f"verify_hashes failed BEFORE evaluation: {list(prov.hash_problems)[:3]}")
    if require_clean and prov.git_dirty:
        raise RuntimeError(f"stage=exp upload requested but the tree is dirty before evaluation (HEAD "
                           f"{prov.git_sha[:8]}); commit first")
    return prov


def _prov_record(prov: Any) -> dict[str, Any]:
    """Audit #71 corr. 3 (P2): called right after ``preflight_provenance``, BEFORE any cache / score / label read, so
    ``captured_utc`` and ``script_sha256`` are pre-evaluation facts (before: built when the result dict was
    assembled, after evaluation; script_sha256 hashed at upload). Refuses if the script on disk changed since
    import (then the on-disk SHA would not describe the running code)."""
    on_disk = sha256_file(Path(__file__).resolve())
    if on_disk != SCRIPT_SHA256_AT_IMPORT:
        raise RuntimeError(f"scripts/v2_traincal_regime.py changed since this process imported it "
                           f"({SCRIPT_SHA256_AT_IMPORT[:12]} -> {on_disk[:12]}); re-run from a clean tree")
    return {**prov.as_config(), "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "captured": "before_evaluation", "script_sha256": SCRIPT_SHA256_AT_IMPORT}


def calibrate_on_traincal(
    method: str,
    *,
    n_boot: int = N_BOOT,
    require_clean: bool = False,
    clean_wait_min: float = 5.0,
) -> dict[str, Any]:
    """Freeze operational thresh_p strictly on frozen TRAIN-CAL-v1 via ``open_slot(..., allow_unfrozen=False)``."""
    import smiyc_wrapper as sw
    from roadobs.cache_io import CACHE_ROOT, npz_sha_verified_count, slot_dir
    from roadobs.train_cal_cache import SPLIT as TC_SPLIT
    from roadobs.train_cal_cache import SLOT_SPECS
    from roadobs.train_cal_cache import TRAIN_CAL_MANIFEST_SHA256 as TC_MANIFEST_SHA256
    from roadobs.train_cal_cache import locate_manifest, open_slot

    slots = _resolve_traincal_slots(method)  # audit #70 corr. 1: unknown/"cache" methods refused before any read
    man_p, is_frozen = locate_manifest(allow_unfrozen=False)
    if is_frozen is not True or str(man_p.relative_to(WS)) != TRAINCAL_MANIFEST_REL:
        raise RuntimeError(f"TRAIN-CAL manifest must be frozen in manifests/, got {man_p} ({is_frozen!r})")
    check_target_allowed(TC_SPLIT, man_p)
    prov = preflight_provenance(method, man_p, require_clean=require_clean, clean_wait_min=clean_wait_min)
    prov_rec = _prov_record(prov)  # audit #71 corr. 3: captured_utc + script_sha256 before any read
    frozen_pins = _frozen_slot_pins()
    # audit #73 (P1): items AND entries (seq_id) from one read of the pinned bytes; no sw.load_manifest re-read
    raw, entries, man_sha = read_manifest_verified(man_p, TC_MANIFEST_SHA256)
    check_manifest_sha_concordance(man_sha, pin=TC_MANIFEST_SHA256, provenance=prov.manifest_sha256)

    loaded: dict[str, tuple[Path, dict[str, dict[str, Any]], str]] = {}
    pins: dict[str, dict[str, Any]] = {}
    for role, (tag, key) in slots.items():
        meta, recs, _, rep = open_slot(tag, allow_unfrozen=False, verify_frames=True)
        check_slot_report(tag, rep, frozen_pins)
        check_manifest_sha_concordance(man_sha, **{f"open_slot_{tag}": rep.get("manifest_sha256")})
        if SLOT_SPECS[tag]["family"] == "uem":  # audit #72 corr. 3: precision from the slot's own (key-bound) meta
            check_uem_preproc_matches_slot(uem_cache_preproc(meta), method, f"TRAIN-CAL slot {tag!r}")
        cdir = slot_dir(CACHE_ROOT, TC_SPLIT, tag)
        loaded[role] = (cdir, recs, key)
        pins[role] = {
            "dir": str(cdir.relative_to(WS)),
            "tag": tag,
            "schema": meta["schema"],
            "cache_key": rep["cache_key"],
            "git_sha": rep["git_sha"],
            "frames_jsonl_sha256": rep["frames_jsonl_sha256"],
            "n_frames": int(rep["n_frames"]),
            "npz_rehashed": int(rep["npz_rehashed"]),
            "manifest_frozen": True,
            "pinned": True,
            "score_key": key,
        }

    ev = sw.SMIYCEvaluator(
        entries,
        sw.EvalConfig(track="obstacle", exact_pixel_metrics=False, spill_dir="/tmp"),
    )
    t0 = time.perf_counter()
    c0 = npz_sha_verified_count()
    for e, item in zip(entries, raw["items"], strict=True):
        if e.image_id != item.get("image_id"):
            raise ValueError(f"manifest entry/item id mismatch: {e.image_id!r} != {item.get('image_id')!r}")
        lbl = load_label_verified(item, raw.get("label_remap", {}))  # audit #72 corr. 2: decoded from hashed bytes
        score = _compute_score(method, e.image_id, loaded)
        ev.add(e.image_id, score, lbl)
    n_npz_verified = int(npz_sha_verified_count() - c0)
    res = ev.finalize()
    assert res.n_evaluated == 295 and res.n_manifest == 295, (res.n_evaluated, res.n_manifest)
    expected_reads = 295 * len(loaded)
    assert n_npz_verified == expected_reads, f"n_npz_sha_verified_at_read={n_npz_verified} != {expected_reads}"
    wall_s = time.perf_counter() - t0

    donor_p = WS / TRAINCAL_DONOR_TRACE
    out: dict[str, Any] = {
        "schema": "roadobs.traincal_regime_b_calibration/v2",
        "prereg": "PREREG_V2 §4",
        "decision": "DEC-010",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": method,
        "calibration_split": TC_SPLIT,
        "manifest_frozen": True,
        "track": "obstacle",
        "threshold_rule": THRESHOLD_RULE,
        "e05_fisher_spec": _e05_spec(method),
        "validity_disclosure": VALIDITY_DISCLOSURE,
        "manifest": str(man_p.relative_to(WS)),
        "manifest_sha256": man_sha,
        "donor_trace": TRAINCAL_DONOR_TRACE if donor_p.exists() else None,
        "donor_trace_sha256": sha256_file(donor_p) if donor_p.exists() else None,
        "cache_pins": pins,
        "n_evaluated": res.n_evaluated,
        "n_manifest": res.n_manifest,
        "n_npz_sha_verified_at_read": n_npz_verified,
        "frozen_thresh_p": float(res.thresh_p),
        "frozen_thresh_p_fp16": float(np.float16(res.thresh_p)),
        "traincal_metrics": res.metrics,
        "provenance_before_eval": prov_rec,
        "wall_s": round(wall_s, 2),
    }
    if n_boot > 0:
        out["traincal_bootstrap"] = {
            st: _block_bootstrap_one(res, st, n_boot=n_boot, seed=BOOT_SEED) for st in BOOT_STATS
        }
    return out


def check_eval_target(split: str, method: str) -> Path:
    """Cheap target checks (no file reads beyond the manifest): known non-TRAIN-CAL split, pinned method, precision."""
    from roadobs.cache_io import CachePolicyError
    from roadobs.governance import tier_of
    from roadobs.train_cal_cache import SPLIT as TC_SPLIT

    if split == TC_SPLIT or "train-cal" in split.lower():
        raise CachePolicyError(f"{split!r} is the calibration split: TRAIN-CAL-v1 is read only by `calibrate` via "
                               "train_cal_cache.open_slot (DEC-010 pins), never as a dual-regime target (audit #70)")
    if split not in SPLIT_SPECS:
        raise ValueError(f"unknown split {split!r}; known: {sorted(SPLIT_SPECS)}")
    if method not in VALID_METHODS:
        raise CalibrationError(f"method {method!r} has no DEC-010 pinned TRAIN-CAL slots")
    if tier_of(split) == "CONFIRM" and method in TF32_METHODS:
        raise ValueError(f"CONFIRM split {split!r} uses fp32 UEM cache; use method='uem' / 'e05_fisher', not {method!r}")
    if method in TF32_METHODS and split not in TF32_CONTROL_SPLITS:
        # audit #71 corr. 1 (P1): RA-60 (EXPLORE) accepted uem_tf32 with fp32 scores + TF32 thresholds
        raise ValueError(f"TF32 control {method!r} is restricted to {TF32_CONTROL_SPLITS} (TF32 UEM target cache); "
                         f"{split!r} has fp32 UEM maps: use 'uem' / 'e05_fisher'")
    if method in ("uem", "e05_fisher") and not SPLIT_SPECS[split]["uem_fp32_tag"]:
        raise ValueError(f"{split!r} has no fp32 UEM cache: method {method!r} would read the TF32 cache under an fp32 "
                         "label; use 'uem_tf32' / 'e05_fisher_tf32' (precision stated, EXPLORE control)")
    man_p = WS / SPLIT_SPECS[split]["manifest"]
    check_target_allowed(split, man_p)
    return man_p


def verify_frozen_calibration(methods: list[str] | tuple[str, ...] = VALID_METHODS) -> dict[str, Any]:
    """Threshold conformity (audit #70 corr. 1): recompute each method's threshold from the DEC-010 pinned slots via
    ``calibrate_on_traincal`` (open_slot, npz re-hash, no bootstrap) and require exact equality with the frozen
    bundle: frozen_thresh_p, its fp16 rounding, every TRAIN-CAL metric, the cache pins and the npz read count."""
    frozen_p = WS / FROZEN_CALIBRATION
    out: dict[str, Any] = {"schema": "roadobs.traincal_calibration_verify/v1", "frozen_bundle": FROZEN_CALIBRATION,
                           "frozen_bundle_sha256": sha256_file(frozen_p), "methods": {}}
    for m in methods:
        cal, rep = load_frozen_calibration(m, frozen_p)
        new = calibrate_on_traincal(m, n_boot=0)
        fields = ("frozen_thresh_p", "frozen_thresh_p_fp16", "cache_pins", "n_evaluated", "n_npz_sha_verified_at_read",
                  "manifest_sha256")
        diff = [k for k in fields if new[k] != cal[k]]
        mk = sorted(set(cal["traincal_metrics"]) | set(new["traincal_metrics"]))
        diff += [f"traincal_metrics.{k}" for k in mk
                 if not (cal["traincal_metrics"].get(k) == new["traincal_metrics"].get(k)
                         or (isinstance(cal["traincal_metrics"].get(k), float)
                             and isinstance(new["traincal_metrics"].get(k), float)
                             and math.isnan(cal["traincal_metrics"][k]) and math.isnan(new["traincal_metrics"][k])))]
        out["methods"][m] = {"equal": not diff, "diff": diff, "frozen_thresh_p": cal["frozen_thresh_p"],
                             "recomputed_thresh_p": new["frozen_thresh_p"], "n_metrics_compared": len(mk),
                             "n_npz_sha_verified_at_read": new["n_npz_sha_verified_at_read"],
                             "provenance_before_eval": new["provenance_before_eval"], "validation": rep,
                             "wall_s": new["wall_s"]}
        print(f"[v2_traincal_regime] verify {m}: equal={not diff} thresh={new['frozen_thresh_p']!r} "
              f"diff={diff[:4]} ({new['wall_s']}s)", flush=True)
    out["all_equal"] = all(v["equal"] for v in out["methods"].values())
    return out


def build_eval_config(
    split: str,
    method: str,
    calibration_path: Path | str,
    *,
    _validated: tuple[dict[str, Any], dict[str, Any]] | None = None,
    _manifest: tuple[dict[str, Any], list[Any], str] | None = None,
) -> tuple[dict[str, Any], Path, dict[str, tuple[Path, dict[str, dict[str, Any]], str]], dict[str, Any],
           dict[str, Any]]:
    """Return (config, manifest, loaded caches, calibration report, verified UEM precision). The calibration is always
    loaded from
    ``calibration_path`` and validated (``load_frozen_calibration``); ``_validated`` only avoids re-validating
    inside ``evaluate_dual_regime``. The config dict is byte-identical to the one registered in 1496629.
    ``_manifest`` = the ``read_manifest_verified`` result of ``evaluate_dual_regime`` (audit #73: the config SHA is the
    SHA of the bytes the evaluation parses); otherwise the manifest is read once here."""
    man_p = check_eval_target(split, method)
    calibration, cal_rep = _validated or load_frozen_calibration(method, calibration_path)
    spec = SPLIT_SPECS[split]

    _raw, entries, man_sha = _manifest if _manifest is not None else read_manifest_verified(man_p)
    cache_spec = _resolve_target_caches(split, method)
    loaded, pins, uem_checked = _load_target_caches(cache_spec, man_p, len(entries), split, method=method)
    frozen_thresh = float(calibration["frozen_thresh_p"])
    if not math.isfinite(frozen_thresh):
        raise ValueError(f"non-finite frozen_thresh_p={frozen_thresh!r}")

    cfg = {
        "protocol": "PREREG_V2 §4 dual-regime (a+b)",
        "decision": "DEC-010",
        "threshold_rule": THRESHOLD_RULE,
        "e05_fisher_spec": _e05_spec(method),
        "validity_disclosure": VALIDITY_DISCLOSURE,
        "method": method,
        "split": split,
        "track": spec["track"],
        "manifest": spec["manifest"],
        "manifest_sha256": man_sha,
        "cache_pins": pins,
        "calibration_split": calibration["calibration_split"],
        "calibration_manifest_frozen": True,
        "calibration_manifest_sha256": calibration["manifest_sha256"],
        "calibration_cache_pins": calibration["cache_pins"],
        "frozen_thresh_p": frozen_thresh,
    }
    return cfg, man_p, loaded, cal_rep, uem_checked


def evaluate_dual_regime(
    split: str,
    method: str,
    calibration_path: Path | str,
    *,
    n_boot: int = N_BOOT,
    require_clean: bool = False,
    clean_wait_min: float = 5.0,
) -> dict[str, Any]:
    import smiyc_wrapper as sw
    from roadobs.cache_io import npz_sha_verified_count
    from roadobs.governance import require_registered

    # audit #70 corr. 1-2 order: target + frozen calibration validated, then full verify_hashes + git provenance,
    # all BEFORE any cache meta / score map / label of the target split is read
    man_p0 = check_eval_target(split, method)
    validated = load_frozen_calibration(method, calibration_path)
    calibration = validated[0]
    prov = preflight_provenance(method, man_p0, require_clean=require_clean, clean_wait_min=clean_wait_min)
    prov_rec = _prov_record(prov)  # audit #71 corr. 3: captured_utc + script_sha256 before any read
    # audit #73 (P1): ONE manifest read; labels (items), entries + seq_id (bootstrap blocks) and the config SHA all
    # come from these bytes, and every other reported SHA (provenance, governance identity) must equal theirs
    vm = read_manifest_verified(man_p0)
    raw, entries, man_sha = vm
    check_target_allowed(split, man_p0, manifest_doc=raw)
    cfg, man_p, loaded, cal_rep, uem_checked = build_eval_config(split, method, calibration_path,
                                                                 _validated=validated, _manifest=vm)
    spec = SPLIT_SPECS[split]
    frozen_thresh = float(cfg["frozen_thresh_p"])
    gov = require_registered(split, cfg, manifest_path=man_p)  # CONFIRM requires prospective commit in registry
    gov["manifest_sha_concordance"] = check_manifest_sha_concordance(
        man_sha, config=cfg["manifest_sha256"], provenance=prov.manifest_sha256,
        governance=gov.get("manifest_sha256"))

    big = len(entries) > 100
    ev_a = sw.SMIYCEvaluator(
        entries,
        sw.EvalConfig(track=spec["track"], fixed_thresh_p=None, exact_pixel_metrics=not big,
                      spill_dir="/tmp" if big else None),
    )
    ev_b = sw.SMIYCEvaluator(
        entries,
        sw.EvalConfig(track=spec["track"], fixed_thresh_p=frozen_thresh, exact_pixel_metrics=False),
    )

    t0 = time.perf_counter()
    c0 = npz_sha_verified_count()
    n_label_verified = 0
    for e, item in zip(entries, raw["items"], strict=True):
        if e.image_id != item.get("image_id"):
            raise ValueError(f"manifest entry/item id mismatch: {e.image_id!r} != {item.get('image_id')!r}")
        lbl = load_label_verified(item, raw.get("label_remap", {}))  # audit #72 corr. 2: decoded from hashed bytes
        n_label_verified += 1
        score = _compute_score(method, e.image_id, loaded)
        ev_a.add(e.image_id, score, lbl)
        ev_b.add(e.image_id, score, lbl)
    n_npz_verified = int(npz_sha_verified_count() - c0)
    expected_reads = len(entries) * len(loaded)
    assert n_npz_verified == expected_reads, f"n_npz_sha_verified_at_read={n_npz_verified} != {expected_reads}"

    res_a = ev_a.finalize()
    res_b = ev_b.finalize()
    wall_s = time.perf_counter() - t0

    for k in ("AP", "AUROC", "FPR95"):
        if abs(res_a.metrics[k] - res_b.metrics[k]) > 1e-12:
            raise RuntimeError(f"threshold-free metric drift between regime (a) and (b) for {k}: "
                               f"{res_a.metrics[k]} vs {res_b.metrics[k]}")

    delta_b_minus_a = {
        k: (res_b.metrics[k] - res_a.metrics[k])
        for k in ("f1_mean", "sIoU_gt", "PPV", "fp_per_frame", "recall_bin_50_256",
                  "recall_bin_256_1024", "recall_bin_1024_4096", "recall_bin_4096_inf")
        if k in res_a.metrics and k in res_b.metrics
        and math.isfinite(res_a.metrics[k]) and math.isfinite(res_b.metrics[k])
    }

    boot: dict[str, Any] = {}
    if n_boot > 0:
        for st in BOOT_STATS:
            boot[st] = {
                "regime_a": _block_bootstrap_one(res_a, st, n_boot=n_boot, seed=BOOT_SEED),
                "regime_b": _block_bootstrap_one(res_b, st, n_boot=n_boot, seed=BOOT_SEED),
                "b_minus_a": _safe_paired_bootstrap(res_a, res_b, st, n_boot=n_boot, seed=BOOT_SEED),
            }

    return {
        "schema": "roadobs.dual_regime_eval/v2",
        "prereg": "PREREG_V2 §4",
        "decision": "DEC-010",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "governance": gov,
        "config": cfg,
        "calibration_file": cal_rep["calibration_file"],
        "calibration_sha256": cal_rep["calibration_sha256"],
        "calibration_validation": cal_rep,
        "provenance_before_eval": prov_rec,
        "n_evaluated": res_a.n_evaluated,
        "n_manifest": res_a.n_manifest,
        "n_npz_sha_verified_at_read": n_npz_verified,
        "n_label_sha_verified_at_read": n_label_verified,
        "uem_precision_verified": uem_checked or None,
        "regime_a_official": {
            "thresh_p": float(res_a.thresh_p),
            "thresh_p_is_fixed": False,
            "metrics": res_a.metrics,
        },
        "regime_b_operational": {
            "thresh_p": float(res_b.thresh_p),
            "thresh_p_is_fixed": True,
            "source_split": calibration["calibration_split"],
            "metrics": res_b.metrics,
            "per_image": res_b.per_image,
            "per_component": res_b.per_component,
        },
        "delta_b_minus_a": delta_b_minus_a,
        "bootstrap": boot,
        "wall_s": round(wall_s, 2),
    }


def _method_ckpts(method: str) -> dict[str, Path]:
    from diag_v2_01 import flowclas_ckpts, uem_ckpts

    if method in ("uem", "uem_tf32"):
        return uem_ckpts()
    if method == "e02_flowclas_raw":
        return flowclas_ckpts(with_sam=False)
    if method == "e03_flowclas_sam":
        return flowclas_ckpts(with_sam=True)
    if method in ("e05_fisher", "e05_fisher_tf32"):
        return {**uem_ckpts(), **flowclas_ckpts(with_sam=False)}
    return uem_ckpts()


def _flatten_forge_metrics(res: dict[str, Any]) -> dict[str, Any]:
    from diag_v2_01 import offline_latency_block

    ma = res["regime_a_official"]["metrics"]
    mb = res["regime_b_operational"]["metrics"]
    metrics: dict[str, Any] = {**mb, **offline_latency_block()}
    if "n_npz_sha_verified_at_read" in res:
        metrics["n_npz_sha_verified_at_read"] = float(res["n_npz_sha_verified_at_read"])
    for k, v in ma.items():
        if isinstance(v, (int, float)):
            metrics[f"regime_a_{k}"] = float(v)
    for k, v in mb.items():
        if isinstance(v, (int, float)):
            metrics[f"regime_b_{k}"] = float(v)
    for k, v in res.get("delta_b_minus_a", {}).items():
        if isinstance(v, (int, float)):
            metrics[f"delta_b_minus_a_{k}"] = float(v)
    for st, b in res.get("bootstrap", {}).items():
        for reg_key, prefix in (("regime_a", "ci95_a"), ("regime_b", "ci95_b"), ("b_minus_a", "ci95_b_minus_a")):
            sub = b.get(reg_key, {})
            if "lo" in sub and "hi" in sub:
                metrics[f"{prefix}_{st}_lo"] = float(sub["lo"])
                metrics[f"{prefix}_{st}_hi"] = float(sub["hi"])
            if "delta" in sub:
                metrics[f"{prefix}_{st}_delta"] = float(sub["delta"])
    return {k: (float("nan") if isinstance(v, float) and not math.isfinite(v) else v) for k, v in metrics.items()}


def upload_dual_to_forge(
    res: dict[str, Any],
    *,
    out_json: Path,
    task_id: str,
    stage: str = "exp",
    mode: str = "online",
    group: str = "V2-02-complementarity",
    agent: str = "gemini",
    run_dir: Path | None = None,
) -> str | None:
    from roadobs.governance import tier_tags
    from roadobs.tracking import ForgeRun, Provenance, _load_verify_hashes, git_state

    cfg = res["config"]
    split = cfg["split"]
    method = cfg["method"]
    man_p = WS / cfg["manifest"]
    # audit #70 corr. 2: the Forge provenance is the one captured BEFORE evaluation (git_sha/dirty, eval_sha, full
    # verify_hashes, ckpt + manifest SHA); the upload only re-checks that eval/ + manifests/ still verify and that the
    # manifest is unchanged, and records the upload HEAD separately (a council commit may land mid-run).
    pre = dict(res["provenance_before_eval"])
    pre.pop("captured_utc", None)
    pre.pop("captured", None)
    pre_script_sha = pre.pop("script_sha256", None)
    if not (isinstance(pre_script_sha, str) and len(pre_script_sha) == 64):
        raise RuntimeError("provenance_before_eval has no script_sha256 captured before evaluation (audit #71 corr. 3)")
    pre["hash_problems"] = tuple(pre.get("hash_problems") or ())
    prov = Provenance(**pre)
    ok, problems = _load_verify_hashes().verify(WS)
    if not ok:
        raise RuntimeError(f"verify_hashes fails at upload (was OK before evaluation): {problems[:3]}")
    if sha256_file(man_p) != prov.manifest_sha256:
        raise RuntimeError(f"{man_p.name} changed between evaluation and upload")
    # audit #73 (P1): config, provenance and governance must report the SHA of the bytes the evaluation parsed
    check_manifest_sha_concordance(str(cfg.get("manifest_sha256")), provenance=prov.manifest_sha256,
                                   governance=(res.get("governance") or {}).get("manifest_sha256"))
    up_sha, up_dirty = git_state(WS)
    metrics = _flatten_forge_metrics(res)
    allow_nan = {k for k, v in metrics.items() if isinstance(v, float) and math.isnan(v)}
    reserved = set(prov.as_config()) | {"stage", "task_id", "agent", "split", "prereg_id", "seed", "queue_job_id",
                                        "python", "wandb_version"}
    safe_cfg = {(f"cfg_{k}" if k in reserved else k): v for k, v in cfg.items()}
    safe_cfg["governance"] = res["governance"]
    safe_cfg["script_sha256"] = pre_script_sha  # audit #71 corr. 3: the code that computed the numbers
    safe_cfg["upload_script_sha256"] = sha256_file(Path(__file__).resolve())
    safe_cfg["calibration_sha256"] = res.get("calibration_sha256")
    safe_cfg["calibration_validation"] = res.get("calibration_validation")
    safe_cfg["provenance_captured_utc"] = res["provenance_before_eval"].get("captured_utc")
    safe_cfg["upload_git_sha"], safe_cfg["upload_git_dirty"] = up_sha, up_dirty
    # UEM precision actually read: from the target cache meta, bound to its cache_key (audit #72 corr. 3), never from
    # the directory name; not part of the registered config hash
    uv = res.get("uem_precision_verified")
    if method in ("uem", "uem_tf32", "e05_fisher", "e05_fisher_tf32"):
        if not (isinstance(uv, dict) and uv.get("precision") in ("fp32", "tf32", "bf16")
                and uv.get("bound_by") == "cache_key re-derived from cache_meta fields"):
            raise RuntimeError(f"{method}: result has no key-bound uem_precision_verified (audit #72 corr. 3)")
        safe_cfg["uem_precision"] = uv["precision"]
        safe_cfg["uem_preproc_verified"] = uv["preproc"]
    else:
        safe_cfg["uem_precision"] = None
    safe_cfg["latency_scope"] = "offline_cpu_from_cache (NaN by design; end-to-end in V2-08-efficiency)"
    safe_cfg["primary_summary_regime"] = "regime_b_operational (frozen TRAIN-CAL thresh_p); regime_a_* also logged"
    kw: dict[str, Any] = {"run_dir": run_dir} if run_dir is not None else {}
    with ForgeRun(
        stage=stage,
        task_id=task_id,
        agent=agent,
        split=split,
        prereg_id="PREREG_V2",
        provenance=prov,
        config=safe_cfg,
        mode=mode,
        tags=(f"group:{group}", "regime:dual-a-b", f"method:{method}", *tier_tags(split)),
        **kw,
    ) as run:
        run.log_artifact_file(out_json, name=f"{task_id}-json", artifact_type="regime-b-eval")
        run.finalize(
            n_evaluated=res["n_evaluated"],
            n_manifest=res["n_manifest"],
            metrics=metrics,
            per_image=res["regime_b_operational"]["per_image"],
            per_component=res["regime_b_operational"]["per_component"] or None,
            allow_nan_keys=allow_nan,
        )
        print(f"[v2_traincal_regime] Forge ({mode}): run_id={run.run_id} url={run.url}", flush=True)
        return run.run_id


def _refused(fn: Any, *exc_types: type[BaseException], expect: str = "") -> bool:
    try:
        fn()
    except exc_types as exc:
        return expect in str(exc)
    return False


def _calibration_conformity_checks() -> dict[str, bool]:
    """Audit #70 corr. 1: the open_slot bypasses (``calibrate --methods cache``, direct TRAIN-CAL evaluation) and every
    non-conforming calibration (origin, SHA, DEC-010 pins, threshold) are refused. Reads only configs/ + manifests/."""
    import copy

    import roadobs.train_cal_cache as tcc
    from roadobs.cache_io import CachePolicyError

    c: dict[str, bool] = {}
    frozen_p = WS / FROZEN_CALIBRATION
    bundle = json.loads(frozen_p.read_text(encoding="utf-8"))
    c["real_frozen_bundle_sha"] = sha256_file(frozen_p) == FROZEN_CALIBRATION_SHA256
    c["real_bundle_conforms_all_methods"] = all(
        load_frozen_calibration(m, frozen_p)[1]["frozen_bundle"] == FROZEN_CALIBRATION for m in VALID_METHODS)

    # bypass 1: `calibrate --methods cache` (and any unpinned method) refused before open_slot is ever called
    calls: list[str] = []
    orig_open = tcc.open_slot
    tcc.open_slot = lambda *a, **k: calls.append("open_slot")  # type: ignore[assignment]  # noqa: E731
    try:
        c["refuse_calibrate_method_cache"] = _refused(lambda: calibrate_on_traincal("cache"), ValueError,
                                                      expect="unsupported") and not calls
    finally:
        tcc.open_slot = orig_open
    c["cache_method_not_a_cli_choice"] = "cache" not in VALID_METHODS
    # bypass 2: TRAIN-CAL-v1 as a direct dual-regime target (old SPLIT_SPECS entry read it via _load_target_caches)
    c["refuse_traincal_eval_target"] = (
        _refused(lambda: check_eval_target("TRAIN-CAL-v1", "uem"), CachePolicyError, expect="calibration split")
        and _refused(lambda: evaluate_dual_regime("TRAIN-CAL-v1", "uem", frozen_p, n_boot=0), CachePolicyError,
                     expect="calibration split")
        and "TRAIN-CAL-v1" not in SPLIT_SPECS)
    c["refuse_traincal_cache_dir_as_target"] = _refused(
        lambda: _load_target_caches({"primary": (WS / "cache" / "score_maps" / "TRAIN-CAL-v1" / "uem_dd_z1_fp32",
                                                 "llr")}, WS / "manifests" / "road_anomaly_60.json", 60,
                                    "RA-classic-60", method="uem"), CachePolicyError, expect="open_slot")

    with tempfile.TemporaryDirectory() as td:
        n = [0]

        def mutant(fn: Any, text: str | None = None) -> tuple[Path, str]:
            b = copy.deepcopy(bundle)
            fn(b)
            n[0] += 1
            p = Path(td) / f"mut{n[0]}.json"
            # indent=1: never byte-identical to the real bundle (indent=2), so the sim pin != the real pin
            p.write_text(text if text is not None else json.dumps(b, indent=1) + "\n", encoding="utf-8")
            return p, sha256_file(p)

        def refused_sim(method: str, fn: Any, expect: str) -> bool:
            p, sha = mutant(fn)
            return _refused(lambda: load_frozen_calibration(method, p, _pinned_sha256=sha), CalibrationError,
                            expect=expect)

        p0, s0 = mutant(lambda b: None)
        c["sim_unmutated_copy_passes"] = load_frozen_calibration("e05_fisher", p0, _pinned_sha256=s0)[1][
            "frozen_bundle"] == "simulated"
        # SHA: any byte change, even a semantically identical one, is refused under the real pin
        p1, _ = mutant(lambda b: None, text=frozen_p.read_text(encoding="utf-8") + "\n")
        c["refuse_bundle_sha_mismatch"] = _refused(lambda: load_frozen_calibration("uem", p1), CalibrationError,
                                                   expect="!= frozen DEC-010 bundle")

        def consistent_thresh(b: dict[str, Any]) -> None:
            m = b["methods"]["uem"]
            m["frozen_thresh_p"] = m["traincal_metrics"]["thresh_p"] = -0.5
            m["frozen_thresh_p_fp16"] = float(np.float16(-0.5))
        p2, s2 = mutant(consistent_thresh)
        c["refuse_consistent_threshold_edit_by_sha"] = (
            load_frozen_calibration("uem", p2, _pinned_sha256=s2)[0]["frozen_thresh_p"] == -0.5
            and _refused(lambda: load_frozen_calibration("uem", p2), CalibrationError, expect="!= frozen DEC-010"))
        single_p, single_s = mutant(lambda b: None, text=json.dumps(bundle["methods"]["uem"]))
        c["refuse_single_method_dict"] = _refused(
            lambda: load_frozen_calibration("uem", single_p, _pinned_sha256=single_s), CalibrationError,
            expect="bundle")

        def setm(meth: str, /, **kv: Any) -> Any:
            return lambda b: b["methods"][meth].update(kv)

        def setpin(meth: str, role: str, /, **kv: Any) -> Any:
            return lambda b: b["methods"][meth]["cache_pins"][role].update(kv)

        flip = (lambda h: ("0" if h[0] != "0" else "1") + h[1:])
        up = bundle["methods"]["uem"]["cache_pins"]["primary"]
        muts: dict[str, tuple[str, Any, str]] = {
            "origin_bundle_decision": ("uem", lambda b: b.update(decision="DEC-007"), "decision"),
            "origin_bundle_script": ("uem", lambda b: b.update(script_sha256="0" * 64), "script_sha256"),
            "origin_split": ("uem", setm("uem", calibration_split="DEV-synth-v1"), "calibration_split"),
            "origin_manifest_path": ("uem", setm("uem", manifest="results/v2/train_cal_v1.manifest.json"),
                                     "'manifest'"),
            "origin_manifest_sha": ("uem", setm("uem", manifest_sha256="0" * 64), "manifest_sha256"),
            "origin_unfrozen": ("uem", setm("uem", manifest_frozen=False), "manifest_frozen"),
            "origin_method_entry": ("uem", setm("uem", method="e02_flowclas_raw"), "'method'"),
            "origin_n_evaluated": ("uem", setm("uem", n_evaluated=294), "n_evaluated"),
            "origin_schema": ("uem", setm("uem", schema="x/v1"), "'schema'"),
            "pin_cache_key": ("uem", setpin("uem", "primary", cache_key=flip(up["cache_key"])), "cache_key"),
            "pin_git_sha": ("uem", setpin("uem", "primary", git_sha=flip(up["git_sha"])), "git_sha"),
            "pin_frames_sha": ("uem", setpin("uem", "primary", frames_jsonl_sha256=flip(up["frames_jsonl_sha256"])),
                               "frames_jsonl_sha256"),
            "pin_tag_tf32_for_fp32": ("uem", setpin("uem", "primary", tag="uem_dd_z1_tf32_wb9_naive"), "tag"),
            "pin_score_key": ("uem", setpin("uem", "primary", score_key="ood"), "score_key"),
            "pin_dir": ("uem", setpin("uem", "primary", dir="cache/score_maps/DEV-synth-v1/uem_dd_z1_fp32"), "dir"),
            "pin_npz_rehashed": ("uem", setpin("uem", "primary", npz_rehashed=0), "npz_rehashed"),
            "pin_unpinned": ("uem", setpin("uem", "primary", pinned=False), "pinned"),
            "pin_role_missing": ("e05_fisher", lambda b: b["methods"]["e05_fisher"]["cache_pins"].pop("flowclas"),
                                 "roles"),
            "pin_npz_reads": ("e05_fisher", setm("e05_fisher", n_npz_sha_verified_at_read=295),
                              "n_npz_sha_verified_at_read"),
            "thresh_one_ulp": ("uem", setm("uem", frozen_thresh_p=float(np.nextafter(
                bundle["methods"]["uem"]["frozen_thresh_p"], 1.0))), "traincal_metrics.thresh_p"),
            "thresh_nan": ("uem", setm("uem", frozen_thresh_p=float("nan")), "finite"),
            "thresh_string": ("uem", setm("uem", frozen_thresh_p="-0.0856"), "finite"),
            "thresh_fp16": ("uem", setm("uem", frozen_thresh_p_fp16=0.0), "fp16"),
            "thresh_fixed_run": ("uem", lambda b: b["methods"]["uem"]["traincal_metrics"].update(thresh_p_is_fixed=1.0),
                                 "fixed threshold"),
        }
        for name, (m, fn, expect) in muts.items():
            c[f"refuse_{name}"] = refused_sim(m, fn, expect)
    return c


def _audit71_checks() -> dict[str, bool]:
    """Audit #71 corr. 1-3, synthetic only (no real cache / CONFIRM read): TF32 controls restricted to DEV-synth,
    calibration hashed and parsed from the same bytes, pre-evaluation captured_utc + script_sha256, external npz
    paths refused."""
    import roadobs.train_cal_cache as tcc
    from roadobs.cache_io import CachePolicyError, check_record_file, read_cached_frame
    from roadobs.tracking import Provenance

    c: dict[str, bool] = {}
    # corr. 1 (P1): TF32 controls only on DEV-synth-v1; the cache precision must match the calibrated slot
    for split in ("RA-classic-60", "SMIYC-OT-val-30", "SMIYC-AT-val-10"):
        for m in TF32_METHODS:
            c[f"tf32_refused_{m}_{split}"] = (  # CONFIRM splits are refused earlier by the CONFIRM rule
                _refused(lambda s=split, mm=m: check_eval_target(s, mm), ValueError, expect="restricted to")
                or _refused(lambda s=split, mm=m: check_eval_target(s, mm), ValueError, expect="CONFIRM split"))
            c[f"tf32_cache_mismatch_{m}_{split}"] = _refused(lambda s=split, mm=m: _resolve_target_caches(s, mm),
                                                             CalibrationError, expect="precision mismatch")
    for m in TF32_METHODS:
        c[f"tf32_allowed_{m}_devsynth"] = (check_eval_target("DEV-synth-v1", m).name == "dev_synth_v1.json"
                                           and all("tf32" in d.name for r, (d, _) in
                                                   _resolve_target_caches("DEV-synth-v1", m).items() if r != "flowclas"))
    c["fp32_uem_still_allowed_ra60"] = "fp32" in _resolve_target_caches("RA-classic-60", "uem")["primary"][0].name

    # corr. 2 (P1): a bundle rewritten right after the read (between hash and parse in the old code) is not used:
    # the threshold returned is the one of the hashed bytes, and the file is read exactly once
    frozen_p = WS / FROZEN_CALIBRATION
    good = frozen_p.read_bytes()
    b = json.loads(good)
    t0 = b["methods"]["uem"]["frozen_thresh_p"]
    b["methods"]["uem"]["frozen_thresh_p"] = t0 * 0.5
    bad_bytes = (json.dumps(b, indent=2) + "\n").encode()
    with tempfile.TemporaryDirectory() as td:
        tgt = (Path(td) / "traincal_thresholds_v1.json").resolve()
        tgt.write_bytes(good)
        reads: list[str] = []
        orig_rb, orig_rt, orig_open = Path.read_bytes, Path.read_text, Path.open

        inside = [False]

        def _rb(self: Path) -> bytes:
            inside[0] = True
            try:
                data = orig_rb(self)  # pathlib's read_bytes opens via Path.open: one read, not counted twice
            finally:
                inside[0] = False
            if self.resolve() == tgt:
                reads.append("read_bytes")
                orig_open(tgt, "wb").write(bad_bytes)  # race: file rewritten after the single read
            return data

        def _rt(self: Path, *a: Any, **k: Any) -> str:
            if self.resolve() == tgt:
                reads.append("read_text")
            return orig_rt(self, *a, **k)

        def _op(self: Path, *a: Any, **k: Any) -> Any:
            if self.resolve() == tgt and not inside[0]:
                reads.append("open")
            return orig_open(self, *a, **k)
        import builtins
        orig_bopen = builtins.open

        def _bop(file: Any, *a: Any, **k: Any) -> Any:
            if isinstance(file, (str, Path)) and Path(file).resolve() == tgt:
                reads.append("builtins.open")
            return orig_bopen(file, *a, **k)
        Path.read_bytes, Path.read_text, Path.open = _rb, _rt, _op  # type: ignore[method-assign]
        builtins.open = _bop
        try:
            cal, rep = load_frozen_calibration("uem", tgt, _pinned_sha256=hashlib.sha256(good).hexdigest())
        finally:
            Path.read_bytes, Path.read_text, Path.open = orig_rb, orig_rt, orig_open  # type: ignore[method-assign]
            builtins.open = orig_bopen
        c["calibration_same_bytes_threshold"] = cal["frozen_thresh_p"] == t0 and rep["calibration_sha256"] == \
            hashlib.sha256(good).hexdigest()
        c["calibration_single_read"] = reads == ["read_bytes"] and orig_rb(tgt) == bad_bytes
        c["calibration_rewritten_refused_next_load"] = _refused(
            lambda: load_frozen_calibration("uem", tgt, _pinned_sha256=hashlib.sha256(good).hexdigest()),
            CalibrationError, expect="calibration sha256")

    # corr. 3 (P2): captured_utc + script_sha256 recorded right after preflight, before build_eval_config/open_slot
    fake_prov = Provenance(git_sha="e" * 40, git_dirty=False, ckpt_sha256="none", manifest_sha256="none",
                           eval_sha="d" * 64, hashes_verified=True)
    rec = _prov_record(fake_prov)
    c["prov_record_script_sha_at_import"] = (rec["script_sha256"] == SCRIPT_SHA256_AT_IMPORT
                                             == sha256_file(Path(__file__).resolve())
                                             and rec["captured"] == "before_evaluation" and "captured_utc" in rec)
    g = globals()
    orig_sha = g["SCRIPT_SHA256_AT_IMPORT"]
    try:
        g["SCRIPT_SHA256_AT_IMPORT"] = "0" * 64
        c["prov_record_refuses_script_changed_since_import"] = _refused(lambda: _prov_record(fake_prov), RuntimeError,
                                                                        expect="changed since this process")
    finally:
        g["SCRIPT_SHA256_AT_IMPORT"] = orig_sha
    calls: list[str] = []
    orig_pf, orig_pr, orig_bec, orig_os = g["preflight_provenance"], g["_prov_record"], g["build_eval_config"], \
        tcc.open_slot

    def _pr(p: Any) -> dict[str, Any]:
        calls.append("prov_record")
        return orig_pr(p)

    def _stop(name: str) -> Any:
        def f(*a: Any, **k: Any) -> Any:
            calls.append(name)
            raise RuntimeError(f"synthetic stop at {name}")
        return f
    try:
        g["preflight_provenance"] = lambda *a, **k: (calls.append("preflight"), fake_prov)[1]
        g["_prov_record"] = _pr
        g["build_eval_config"] = _stop("build_eval_config")
        tcc.open_slot = _stop("open_slot")  # type: ignore[assignment]
        c["evaluate_prov_record_before_reads"] = _refused(
            lambda: evaluate_dual_regime("RA-classic-60", "uem", WS / FROZEN_CALIBRATION, n_boot=0), RuntimeError,
            expect="synthetic stop") and calls == ["preflight", "prov_record", "build_eval_config"]
        calls.clear()
        # audit #73: the stub provenance reports the pinned TRAIN-CAL manifest SHA (else refused by the concordance)
        import dataclasses as _dc
        from roadobs.train_cal_cache import TRAIN_CAL_MANIFEST_SHA256 as _tc_sha
        g["preflight_provenance"] = lambda *a, **k: (calls.append("preflight"),
                                                     _dc.replace(fake_prov, manifest_sha256=_tc_sha))[1]
        c["calibrate_prov_record_before_open_slot"] = _refused(
            lambda: calibrate_on_traincal("uem", n_boot=0), RuntimeError, expect="synthetic stop"
        ) and calls == ["preflight", "prov_record", "open_slot"]
    finally:
        g["preflight_provenance"], g["_prov_record"], g["build_eval_config"] = orig_pf, orig_pr, orig_bec
        tcc.open_slot = orig_os  # type: ignore[assignment]

    # corr. 3 (P2): npz paths outside the slot are refused (frames.jsonl ``file`` must be a bare *.npz)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "slot"
        d.mkdir()
        np.savez_compressed(d / "f0.npz", llr=np.zeros((2, 2), np.float16))
        (Path(td) / "outside.npz").write_bytes((d / "f0.npz").read_bytes())
        sha = sha256_file(d / "f0.npz")
        ok_rec = {"image_id": "f0", "file": "f0.npz", "sha256": sha}
        c["npz_bare_name_reads"] = read_cached_frame(d, ok_rec)["llr"].shape == (2, 2)
        for name, f in (("dotdot", "../outside.npz"), ("abs", str(Path(td) / "outside.npz")), ("subdir", "a/f0.npz"),
                        ("hidden", ".f0.npz"), ("not_npz", "f0.json"), ("backslash", "..\\outside.npz")):
            r = dict(ok_rec, file=f)
            c[f"npz_external_refused_{name}"] = (_refused(lambda rr=r: check_record_file(rr, d), CachePolicyError,
                                                          expect="external npz path refused")
                                                 and _refused(lambda rr=r: read_cached_frame(d, rr), CachePolicyError,
                                                              expect="external npz path refused"))
    return c


def _audit72_checks() -> dict[str, bool]:
    """Audit #72 corr. 2-3. Reads only EXPLORE data (RA-60 labels, DEV-synth / RA-60 cache meta + frames.jsonl, a
    temp copy of the DEV-synth UEM slot with hardlinked npz) and CONFIRM *registry* entries (configs/, no cache)."""
    import builtins
    import shutil

    import cv2
    from eval_uem_dd import load_label
    from roadobs.cache_io import CACHE_ROOT, CachePolicyError, load_cache_meta, slot_dir

    c: dict[str, bool] = {}
    # corr. 2 (P1): labels decoded from the SHA-verified bytes; read once; no re-open after the hash
    ra = json.loads((WS / "manifests" / "road_anomaly_60.json").read_text(encoding="utf-8"))
    remap = ra.get("label_remap", {})
    c["label_decode_bitexact_ra60_all60"] = all(
        np.array_equal(load_label_verified(it, remap), load_label(WS / it["label"], remap))
        and load_label_verified(it, remap).dtype == np.uint8 for it in ra["items"])
    with tempfile.TemporaryDirectory() as td:
        good_png = Path(td) / "lbl.png"
        a = np.zeros((6, 8), np.uint8)
        a[2:4, 3:5] = 2
        cv2.imwrite(str(good_png), a)
        good = good_png.read_bytes()
        b = a.copy()
        b[:] = 2
        ok_bad, bad_enc = cv2.imencode(".png", b)
        bad = bad_enc.tobytes()
        item = {"image_id": "syn", "label": str(good_png), "label_sha256": hashlib.sha256(good).hexdigest()}
        reads: list[str] = []
        orig_rb, orig_rt, orig_open, orig_imread, orig_bopen = Path.read_bytes, Path.read_text, Path.open, \
            cv2.imread, builtins.open
        inside = [False]

        def _rb(self: Path) -> bytes:
            inside[0] = True
            try:
                data = orig_rb(self)
            finally:
                inside[0] = False
            if self.resolve() == good_png.resolve():
                reads.append("read_bytes")
                with orig_bopen(good_png, "wb") as f:  # race: label rewritten right after the single read
                    f.write(bad)
            return data

        def _op(self: Path, *a: Any, **k: Any) -> Any:
            if self.resolve() == good_png.resolve() and not inside[0]:
                reads.append("Path.open")
            return orig_open(self, *a, **k)

        def _rt(self: Path, *a: Any, **k: Any) -> str:
            if self.resolve() == good_png.resolve():
                reads.append("read_text")
            return orig_rt(self, *a, **k)

        def _bop(file: Any, *a: Any, **k: Any) -> Any:
            if isinstance(file, (str, Path)) and Path(file).resolve() == good_png.resolve():
                reads.append("builtins.open")
            return orig_bopen(file, *a, **k)

        def _imr(*a: Any, **k: Any) -> Any:
            reads.append("cv2.imread")
            return orig_imread(*a, **k)
        Path.read_bytes, Path.open, Path.read_text = _rb, _op, _rt  # type: ignore[method-assign]
        builtins.open, cv2.imread = _bop, _imr
        try:
            got = load_label_verified(item, {"2": 1})
        finally:
            Path.read_bytes, Path.open, Path.read_text = orig_rb, orig_open, orig_rt  # type: ignore[method-assign]
            builtins.open, cv2.imread = orig_bopen, orig_imread
        exp = a.copy()
        exp[exp == 2] = 1
        c["label_race_decoded_hashed_bytes"] = ok_bad and np.array_equal(got, exp) and orig_rb(good_png) == bad
        c["label_single_read_no_reopen"] = reads == ["read_bytes"]
        c["label_rewritten_refused_next_load"] = _refused(lambda: load_label_verified(item, {}), ValueError,
                                                          expect="label sha mismatch")
        c["label_without_sha_refused"] = _refused(
            lambda: load_label_verified({"image_id": "x", "label": str(good_png)}, {}), ValueError,
            expect="no label_sha256")
        man = Path(td) / "m.json"
        man.write_bytes(json.dumps({"items": [item]}).encode())
        c["manifest_once_sha_checked"] = (read_manifest_once(man, hashlib.sha256(man.read_bytes()).hexdigest())
                                          ["items"][0]["image_id"] == "syn"
                                          and _refused(lambda: read_manifest_once(man, "0" * 64), ValueError,
                                                       expect="manifest SHA-256"))

    # corr. 3 (P2): UEM precision from the key-bound meta, independent of the directory name
    for split, tag, want in (("DEV-synth-v1", "uem_dd_z1_tf32_wb9_naive", "tf32"),
                             ("RA-classic-60", "uem_dd_z1_fp32", "fp32")):
        meta, _ = load_cache_meta(slot_dir(CACHE_ROOT, split, tag))
        c[f"uem_meta_precision_bound_{split}"] = uem_cache_preproc(meta)["precision"] == want
    c["target_pins_cover_split_specs"] = all(
        (s, t) in TARGET_CACHE_PINS for s, spec in SPLIT_SPECS.items()
        for k, t in spec.items() if k.endswith("_tag") and t)
    reg = json.loads((WS / "configs" / "method" / "v2_confirm_registry.json").read_text(encoding="utf-8"))
    reg_pins = {(e["config"]["split"], Path(p["dir"]).name): (p["cache_key"], p["git_sha"], p["frames_jsonl_sha256"])
                for e in reg["entries"] if isinstance(e.get("config"), dict)
                for p in e["config"].get("cache_pins", {}).values()}
    c["target_pins_equal_confirm_registry"] = bool(reg_pins) and all(TARGET_CACHE_PINS.get(k) == v
                                                                     for k, v in reg_pins.items())
    src = slot_dir(CACHE_ROOT, "DEV-synth-v1", "uem_dd_z1_tf32_wb9_naive")
    man_p = WS / SPLIT_SPECS["DEV-synth-v1"]["manifest"]
    real_pin = TARGET_CACHE_PINS[("DEV-synth-v1", src.name)]
    with tempfile.TemporaryDirectory(prefix="v2tr_a72_", dir="/var/tmp") as td:  # hardlinks: same fs as cache/
        n = [0]

        def sim(name: str, meta_edit: Any = None) -> tuple[Path, dict[tuple[str, str], tuple[str, str, str]]]:
            n[0] += 1
            d = Path(td) / f"r{n[0]}" / name
            d.mkdir(parents=True)
            shutil.copyfile(src / "frames.jsonl", d / "frames.jsonl")
            m = json.loads((src / "cache_meta.json").read_text(encoding="utf-8"))
            if meta_edit is not None:
                meta_edit(m)
            (d / "cache_meta.json").write_text(json.dumps(m, indent=2, sort_keys=True), encoding="utf-8")
            for npz in src.glob("*.npz"):
                os.link(npz, d / npz.name)
            return d, {("DEV-synth-v1", name): (m["cache_key"], m["git_sha"], m["frames_jsonl_sha256"])}

        def load(d: Path, method: str, pins: dict[tuple[str, str], tuple[str, str, str]]) -> dict[str, Any]:
            return _load_target_caches({"primary": (d, "llr")}, man_p, 484, "DEV-synth-v1", method=method,
                                       _target_pins=pins)[2]

        # a TF32 cache under a misleading fp32 directory name: precision still read as tf32 from the meta
        d, pins = sim("uem_dd_z1_fp32")
        c["sim_tf32_meta_under_fp32_name_is_tf32"] = load(d, "uem_tf32", pins)["precision"] == "tf32"
        c["sim_tf32_meta_under_fp32_name_refused_for_fp32"] = _refused(lambda: load(d, "uem", pins),
                                                                       CalibrationError, expect="precision mismatch")
        # meta preproc rewritten to the fp32 spec under the real key: the key no longer re-derives
        def to_fp32(m: dict[str, Any]) -> None:
            m["preproc"] = {"window": [518, 1036], "stride": [140, 140], "precision": "fp32", "z": 1}
        d, pins = sim("uem_dd_z1_tf32_wb9_naive", to_fp32)
        c["sim_preproc_edit_key_not_rederived_refused"] = _refused(lambda: load(d, "uem", pins), CachePolicyError,
                                                                   expect="does not re-derive")

        # self-consistent attacker: preproc -> fp32 AND cache_key recomputed: only the committed pin catches it
        def to_fp32_rekey(m: dict[str, Any]) -> None:
            from roadobs.cache_io import compute_cache_key
            to_fp32(m)
            m["cache_key"] = compute_cache_key(
                model_name="UEM-D-D", ckpt_sha256=m["ckpt_sha256"], manifest_sha256=sha256_file(man_p),
                preproc_spec=m["preproc"], runner_code_sha256=json.dumps(m["code_sha256"], sort_keys=True),
                extra={"channels": m["channels"]}, git_sha=m["git_sha"])
        d, sim_pins = sim("uem_dd_z1_tf32_wb9_naive", to_fp32_rekey)
        c["sim_rekeyed_fp32_passes_only_with_its_own_pin"] = load(d, "uem", sim_pins)["precision"] == "fp32"
        c["sim_rekeyed_fp32_refused_by_committed_pin"] = _refused(
            lambda: load(d, "uem", {("DEV-synth-v1", d.name): real_pin}), CachePolicyError, expect="cache_key mismatch")
        c["sim_unpinned_target_refused"] = _refused(lambda: load(d, "uem", {}), CachePolicyError,
                                                    expect="no committed TARGET_CACHE_PINS")
        # symlinked npz in a target slot refused (audit #72 corr. 3)
        d, pins = sim("uem_dd_z1_tf32_wb9_naive")
        first = sorted(d.glob("*.npz"))[0]
        first.unlink()
        first.symlink_to(src / first.name)
        c["sim_target_symlinked_npz_refused"] = _refused(lambda: load(d, "uem_tf32", pins), CachePolicyError,
                                                         expect="symlink")
    c["real_src_slot_untouched"] = load_cache_meta(src, expected_cache_key=real_pin[0], expected_git_sha=real_pin[1],
                                                   expected_frames_sha256=real_pin[2])[0]["n_frames"] == 484
    return c


def _audit73_checks() -> dict[str, bool]:
    """Audit #73 (P1): the manifest is read once; items, entries and seq_id (bootstrap blocks) come from the verified
    bytes; config / provenance / governance / TRAIN-CAL pin / open_slot report the SHA of those bytes. 0 npz / labels
    of CONFIRM read (manifest JSON only, as governance already does)."""
    import dataclasses
    import shutil

    import smiyc_wrapper as sw

    import roadobs.cache_io as cio
    import roadobs.governance as gv
    import roadobs.train_cal_cache as tcc
    from roadobs.cache_io import CachePolicyError

    c: dict[str, bool] = {}
    mans = [WS / SPLIT_SPECS[k]["manifest"] for k in SPLIT_SPECS] + [WS / TRAINCAL_MANIFEST_REL]
    n_pairs = 0
    par = True
    for mp in mans:
        _r, ents, sha = read_manifest_verified(mp)
        ref = sw.load_manifest(mp)
        par &= [(e.image_id, e.seq_id) for e in ents] == [(e.image_id, e.seq_id) for e in ref]
        par &= sha == sha256_file(mp)
        n_pairs += len(ents)
    c[f"entries_seq_parity_all_manifests_{n_pairs}"] = par

    ra = WS / SPLIT_SPECS["RA-classic-60"]["manifest"]
    ra_sha = sha256_file(ra)
    orig = json.loads(ra.read_bytes())
    n_seq = len({it["seq_id"] for it in orig["items"]})
    one = json.loads(json.dumps(orig))
    for it in one["items"]:
        it["seq_id"] = "ONE_SEQUENCE"  # the auditor's case: 60 bootstrap blocks -> 1, hashes kept as reported
    one_bytes = json.dumps(one, indent=2).encode("utf-8")
    calls: list[str] = []
    orig_lm, orig_rrb = sw.load_manifest, cio.read_regular_bytes
    with tempfile.TemporaryDirectory(dir="/var/tmp") as td:
        tgt = Path(td) / ra.name
        shutil.copyfile(ra, tgt)

        def _rrb_race(path: Path, what: str = "cache file") -> bytes:
            data = orig_rrb(path, what)
            if Path(path) == tgt:
                calls.append("read")
                tgt.write_bytes(one_bytes)  # rewritten right after the (single) read
            return data

        def _lm_spy(path: Any) -> Any:
            calls.append("load_manifest")
            return orig_lm(path)

        cio.read_regular_bytes, sw.load_manifest = _rrb_race, _lm_spy  # type: ignore[assignment]
        try:
            raw, ents, sha = read_manifest_verified(tgt, ra_sha)
        finally:
            cio.read_regular_bytes, sw.load_manifest = orig_rrb, orig_lm  # type: ignore[assignment]
        c["race_seq_ids_from_hashed_bytes"] = (len({e.seq_id for e in ents}) == n_seq == 60 and sha == ra_sha
                                               and [e.seq_id for e in ents] == [it["seq_id"] for it in raw["items"]])
        c["race_single_read_no_load_manifest"] = calls == ["read"]
        c["race_rewritten_refused_next_read"] = _refused(lambda: read_manifest_verified(tgt, ra_sha), ValueError,
                                                         expect="SHA-256")
        lnk = Path(td) / "link.json"
        lnk.symlink_to(ra)
        c["manifest_symlink_refused"] = _refused(lambda: read_manifest_verified(lnk), CachePolicyError,
                                                 expect="symlink")

    c["concordance_equal_passes"] = check_manifest_sha_concordance("a" * 64, config="a" * 64)["config"] == "a" * 64
    c["concordance_mismatch_refused"] = _refused(
        lambda: check_manifest_sha_concordance("a" * 64, config="a" * 64, governance="b" * 64), RuntimeError,
        expect="discordance")

    class _Stop(Exception):
        pass

    seen: dict[str, Any] = {}

    class _EvStub:
        def __init__(self, entries: Any, cfg: Any) -> None:
            seen["entries"] = list(entries)
            raise _Stop()

    def _lm_one(path: Any) -> Any:  # the in-memory reproduction: a re-read regroups everything to one sequence
        seen["load_manifest_calls"] = seen.get("load_manifest_calls", 0) + 1
        return [sw.ManifestEntry(e.image_id, "ONE_SEQUENCE") for e in orig_lm(path)]

    g = globals()
    orig_ev, orig_pre, orig_req = sw.SMIYCEvaluator, g["preflight_provenance"], gv.require_registered
    sw.SMIYCEvaluator, sw.load_manifest = _EvStub, _lm_one  # type: ignore[assignment,misc]
    try:
        c["evaluate_entries_from_verified_bytes"] = (
            _refused(lambda: evaluate_dual_regime("RA-classic-60", "uem", WS / FROZEN_CALIBRATION, n_boot=0), _Stop)
            and len({e.seq_id for e in seen.get("entries", [])}) == 60 and not seen.get("load_manifest_calls"))
        seen.clear()

        def _pre_bad(*a: Any, **k: Any) -> Any:
            return dataclasses.replace(orig_pre(*a, **k), manifest_sha256="0" * 64)

        g["preflight_provenance"] = _pre_bad
        try:
            c["evaluate_refuses_provenance_sha_discordance"] = _refused(
                lambda: evaluate_dual_regime("RA-classic-60", "uem", WS / FROZEN_CALIBRATION, n_boot=0), RuntimeError,
                _Stop, expect="discordance") and "entries" not in seen
            c["calibrate_refuses_provenance_sha_discordance"] = _refused(
                lambda: calibrate_on_traincal("e02_flowclas_raw", n_boot=0), RuntimeError, _Stop,
                expect="discordance")
        finally:
            g["preflight_provenance"] = orig_pre

        def _req_bad(*a: Any, **k: Any) -> Any:
            return {**orig_req(*a, **k), "manifest_sha256": "0" * 64}

        gv.require_registered = _req_bad  # type: ignore[assignment]
        try:
            c["evaluate_refuses_governance_sha_discordance"] = _refused(
                lambda: evaluate_dual_regime("RA-classic-60", "uem", WS / FROZEN_CALIBRATION, n_boot=0), RuntimeError,
                _Stop, expect="discordance") and "entries" not in seen
        finally:
            gv.require_registered = orig_req  # type: ignore[assignment]
        seen.clear()

        # open_slot: TRAIN-CAL items from the bytes it hashes; bytes != pin at that read -> refused (in memory)
        tc_reads: list[str] = []
        orig_tc_rrb = tcc.read_regular_bytes

        def _tc_spy(path: Path, what: str = "cache file") -> bytes:
            data = orig_tc_rrb(path, what)
            if what == "TRAIN-CAL manifest":
                tc_reads.append(hashlib.sha256(data).hexdigest())
            return data

        tcc.read_regular_bytes = _tc_spy  # type: ignore[assignment]
        try:
            t0 = time.perf_counter()
            c["calibrate_entries_from_verified_bytes"] = (
                _refused(lambda: calibrate_on_traincal("e02_flowclas_raw", n_boot=0), _Stop)
                and len(seen.get("entries", [])) == 295 and not seen.get("load_manifest_calls"))
            c["open_slot_manifest_read_once_pinned_sha"] = tc_reads == [tcc.TRAIN_CAL_MANIFEST_SHA256]
            print(f"[v2_traincal_regime] audit73 calibrate stub {time.perf_counter() - t0:.1f}s", flush=True)
        finally:
            tcc.read_regular_bytes = orig_tc_rrb  # type: ignore[assignment]

        def _tc_mut(path: Path, what: str = "cache file") -> bytes:
            data = orig_tc_rrb(path, what)
            if what == "TRAIN-CAL manifest":
                d = json.loads(data)
                d["items"][0]["seq_id"] = "REGROUPED"
                return json.dumps(d).encode("utf-8")
            return data

        tcc.read_regular_bytes = _tc_mut  # type: ignore[assignment]
        try:
            c["open_slot_refuses_manifest_changed_after_locate"] = _refused(
                lambda: tcc.open_slot("flowclas_raw", allow_unfrozen=False), CachePolicyError, expect="SHA-256 at read")
        finally:
            tcc.read_regular_bytes = orig_tc_rrb  # type: ignore[assignment]
    finally:
        sw.SMIYCEvaluator, sw.load_manifest = orig_ev, orig_lm  # type: ignore[assignment,misc]
    return c


def _preflight_order_checks() -> dict[str, bool]:
    """Audit #70 corr. 2: verify_hashes + git provenance run BEFORE any TRAIN-CAL / target read, and the Forge
    provenance is the pre-evaluation one. Stubs only; zero cache reads."""
    import roadobs.tracking as tr
    import roadobs.train_cal_cache as tcc
    from roadobs.cache_io import npz_sha_verified_count

    c: dict[str, bool] = {}
    man = WS / SPLIT_SPECS["RA-classic-60"]["manifest"]

    class _BadVH:
        @staticmethod
        def verify(repo: Path) -> tuple[bool, list[str]]:
            return False, ["synthetic: eval/ digest mismatch"]

        @staticmethod
        def digest_root(name: str, repo: Path) -> str:
            return "x" * 64

    orig_vh, orig_gs = tr._load_verify_hashes, tr.git_state
    try:
        tr._load_verify_hashes = lambda: _BadVH  # type: ignore[assignment]  # noqa: E731
        c["preflight_refuses_failed_verify_hashes"] = _refused(
            lambda: preflight_provenance("uem", man, require_clean=False, ckpts={}), RuntimeError,
            expect="verify_hashes failed BEFORE evaluation")
        tr._load_verify_hashes = orig_vh
        tr.git_state = lambda repo=WS: ("f" * 40, True)  # type: ignore[assignment]  # noqa: E731
        c["preflight_refuses_dirty_for_exp"] = _refused(
            lambda: preflight_provenance("uem", man, require_clean=True, clean_wait_min=0.0, ckpts={}),
            RuntimeError, expect="dirty before evaluation")
        p = preflight_provenance("uem", man, require_clean=False, ckpts={})
        c["preflight_records_dirty_when_no_upload"] = p.git_dirty is True and p.hashes_verified is True
    finally:
        tr._load_verify_hashes, tr.git_state = orig_vh, orig_gs

    # ordering: a failing preflight stops evaluate / calibrate before build_eval_config / open_slot / any npz read
    g = globals()
    calls: list[str] = []
    orig_pf, orig_bec, orig_open = g["preflight_provenance"], g["build_eval_config"], tcc.open_slot

    def _stop(*a: Any, **k: Any) -> Any:
        calls.append("preflight")
        raise RuntimeError("synthetic preflight stop")
    try:
        g["preflight_provenance"] = _stop
        g["build_eval_config"] = lambda *a, **k: calls.append("build_eval_config")
        tcc.open_slot = lambda *a, **k: calls.append("open_slot")  # type: ignore[assignment]  # noqa: E731
        n0 = npz_sha_verified_count()
        c["evaluate_preflight_before_any_read"] = _refused(
            lambda: evaluate_dual_regime("RA-classic-60", "uem", WS / FROZEN_CALIBRATION, n_boot=0), RuntimeError,
            expect="synthetic preflight stop") and calls == ["preflight"] and npz_sha_verified_count() == n0
        calls.clear()
        c["calibrate_preflight_before_open_slot"] = _refused(
            lambda: calibrate_on_traincal("uem", n_boot=0), RuntimeError, expect="synthetic preflight stop"
        ) and calls == ["preflight"] and npz_sha_verified_count() == n0
    finally:
        g["preflight_provenance"], g["build_eval_config"], tcc.open_slot = orig_pf, orig_bec, orig_open
    return c


def _self_test() -> int:
    """Synthetic-only CPU self-test (reads zero real caches or CONFIRM data; audit #69 corr. 3)."""
    import smiyc_wrapper as sw
    from roadobs.cache_io import CachePolicyError
    from roadobs.governance import GovernanceError, require_registered

    checks: dict[str, bool] = {}

    # 1. FINAL & SOS alias refusals
    for bad in ("HOLDOUT", "SOS", "Street Obstacle Sequences", "S.O.S.", "FS-LaF val", "LaF-NoKnown"):
        refused = False
        try:
            check_target_allowed(bad)
        except CachePolicyError:
            refused = True
        checks[f"refuse_{bad}"] = refused

    # 2. Unregistered CONFIRM target refused
    confirm_refused = False
    try:
        require_registered("LaF-train-G2-stride5-229", {"synthetic_unregistered": True})
    except GovernanceError:
        confirm_refused = True
    checks["refuse_unregistered_confirm"] = confirm_refused

    checks.update(_calibration_conformity_checks())
    checks.update(_preflight_order_checks())
    checks.update(_audit71_checks())
    checks.update(_audit72_checks())
    checks.update(_audit73_checks())

    # 4. Precision mismatch (uem_tf32) refused on CONFIRM (before any cache read)
    tf32_refused = False
    try:
        build_eval_config("LaF-train-G2-stride5-229", "uem_tf32", WS / FROZEN_CALIBRATION)
    except ValueError as exc:
        tf32_refused = "fp32 UEM cache" in str(exc)
    checks["refuse_tf32_on_confirm"] = tf32_refused
    checks["refuse_fp32_label_on_devsynth_tf32_cache"] = all(
        _refused(lambda m=m: check_eval_target("DEV-synth-v1", m), ValueError, expect="no fp32 UEM cache")
        for m in ("uem", "e05_fisher"))
    checks["e05_tf32_spec_states_tf32"] = ("TF32" in str(_e05_spec("e05_fisher_tf32"))
                                           and "fp32" not in str(_e05_spec("e05_fisher_tf32"))
                                           and "fp32" in str(_e05_spec("e05_fisher")) and _e05_spec("uem") is None)

    # 5. Slot resolver pins exact fp32 UEM + E02 raw for Fisher + E03 SAM
    checks["uem_traincal_slot_is_fp32"] = _resolve_traincal_slots("uem")["primary"] == ("uem_dd_z1_fp32", "llr")
    checks["e05_traincal_slots_fp32_raw"] = _resolve_traincal_slots("e05_fisher") == {
        "uem": ("uem_dd_z1_fp32", "llr"), "flowclas": ("flowclas_raw", "score_raw")
    }
    checks["e03_traincal_slot_sam"] = _resolve_traincal_slots("e03_flowclas_sam")["primary"] == (
        "flowclas_official_sam", "score_sam"
    )

    # 6. Synthetic dual-regime evaluation: AP identical, fixed_thresh_p shifts f1_mean / fp_per_frame
    entries, labels = sw._synthetic(n_seq=4, per_seq=2)
    rng = np.random.default_rng(7)
    scores = {e.image_id: (0.1 + 0.7 * (labels[e.image_id] == 1) + rng.normal(0.0, 0.12, labels[e.image_id].shape)).astype(np.float32)
              for e in entries}
    ev_a = sw.SMIYCEvaluator(entries, sw.EvalConfig(track="obstacle", fixed_thresh_p=None))
    ev_b_opt = sw.SMIYCEvaluator(entries, sw.EvalConfig(track="obstacle", fixed_thresh_p=0.45))
    ev_b_high = sw.SMIYCEvaluator(entries, sw.EvalConfig(track="obstacle", fixed_thresh_p=0.95))
    for e in entries:
        ev_a.add(e.image_id, scores[e.image_id], labels[e.image_id])
        ev_b_opt.add(e.image_id, scores[e.image_id], labels[e.image_id])
        ev_b_high.add(e.image_id, scores[e.image_id], labels[e.image_id])
    ra, rb_opt, rb_hi = ev_a.finalize(), ev_b_opt.finalize(), ev_b_high.finalize()
    checks["ap_invariant_regime_b"] = abs(ra.metrics["AP"] - rb_opt.metrics["AP"]) < 1e-12 and abs(ra.metrics["AP"] - rb_hi.metrics["AP"]) < 1e-12
    checks["thresh_p_fixed_flag"] = (ra.metrics["thresh_p_is_fixed"] == 0.0 and rb_opt.metrics["thresh_p_is_fixed"] == 1.0)
    checks["high_thresh_lowers_f1"] = rb_hi.metrics["f1_mean"] < rb_opt.metrics["f1_mean"]
    b_pair = _safe_paired_bootstrap(ra, rb_hi, "f1_mean", n_boot=100, seed=0)
    checks["paired_bootstrap_works"] = "delta" in b_pair and b_pair["delta"] < 0.0

    # 7. Manifest content with SOS alias refused
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "innocent.json"
        mp.write_text(json.dumps({"split": "Street Obstacle Sequences", "items": []}), encoding="utf-8")
        refused = False
        try:
            check_target_allowed("DEV-test", mp)
        except CachePolicyError:
            refused = True
        checks["refuse_manifest_sos_alias"] = refused

    # 8. Full ForgeRun stage=exp contract path (mode=disabled, synthetic payload, git_state mocked clean)
    import roadobs.tracking as tr
    from roadobs.tracking import REQUIRED_EVAL_SUMMARY_KEYS

    orig_gs = tr.git_state
    tr.git_state = lambda repo=WS: ("f" * 40, False)  # noqa: E731
    try:
        with tempfile.TemporaryDirectory() as td:
            outj = Path(td) / "dual.json"
            outj.write_text("{}", encoding="utf-8")
            base_m = {k: 0.5 for k in REQUIRED_EVAL_SUMMARY_KEYS
                      if k not in ("lat_p50_ms", "lat_p95_ms", "vram_peak_alloc_gib", "vram_peak_reserved_gib")}
            fake_res = {
                "governance": {"tier": "EXPLORE",
                               "manifest_sha256": sha256_file(WS / "manifests/road_anomaly_60.json")},
                "config": {"split": "RA-classic-60", "method": "uem", "manifest": "manifests/road_anomaly_60.json",
                           "manifest_sha256": sha256_file(WS / "manifests/road_anomaly_60.json")},
                "n_evaluated": 60,
                "n_manifest": 60,
                "n_npz_sha_verified_at_read": 60,
                "regime_a_official": {"metrics": dict(base_m)},
                "regime_b_operational": {
                    "metrics": dict(base_m, thresh_p_is_fixed=1.0),
                    "per_image": [{"image_id": f"i{i}", "seq_id": f"s{i}", "ap_image": 0.5} for i in range(60)],
                    "per_component": [{"image_id": "i0", "seq_id": "s0", "comp_idx": 0, "area_px": 100,
                                       "area_bin": "50_256", "sIoU": 0.5, "hit_frac": 0.5, "hit_50": True}],
                },
                "delta_b_minus_a": {"f1_mean": -0.01},
                "bootstrap": {},
                "calibration_validation": {"frozen_bundle": "simulated"},
                "uem_precision_verified": {"role": "primary", "precision": "fp32", "preproc": {"precision": "fp32"},
                                           "bound_by": "cache_key re-derived from cache_meta fields"},
                # audit #70 corr. 2: pre-evaluation provenance (eval-time HEAD "e"*40 != upload HEAD "f"*40)
                "provenance_before_eval": {
                    "git_sha": "e" * 40, "git_dirty": False, "ckpt_sha256": "c" * 64,
                    "manifest_sha256": sha256_file(WS / "manifests/road_anomaly_60.json"), "eval_sha": "d" * 64,
                    "hashes_verified": True, "ckpt_sha256_by_name": {"synthetic.pt": "c" * 64}, "hash_problems": [],
                    "manifest_n_items": 60, "captured_utc": "2026-12-25T00:00:00Z", "captured": "before_evaluation",
                    "script_sha256": "a" * 64},
            }
            seen: list[str] = []
            orig_init = tr.ForgeRun.__init__

            def _spy(self: Any, *a: Any, **k: Any) -> None:
                seen.append(k["provenance"].git_sha + "|" + str(k["config"].get("upload_git_sha")) + "|"
                            + str(k["config"].get("script_sha256")) + "|" + str(k["config"].get("uem_precision")))
                orig_init(self, *a, **k)
            tr.ForgeRun.__init__ = _spy  # type: ignore[method-assign]
            try:
                rid = upload_dual_to_forge(fake_res, out_json=outj, task_id="REGIME-B-selftest", stage="exp",
                                           mode="disabled", run_dir=Path(td))
            finally:
                tr.ForgeRun.__init__ = orig_init  # type: ignore[method-assign]
            flat = _flatten_forge_metrics(fake_res)
            checks["forge_exp_contract_pass"] = rid is not None and flat["n_npz_sha_verified_at_read"] == 60.0
            checks["forge_uses_pre_eval_provenance"] = seen == ["e" * 40 + "|" + "f" * 40 + "|" + "a" * 64 + "|fp32"]
            # audit #72 corr. 3: the Forge uem_precision comes from the key-bound meta, never from the dir name
            checks["upload_refuses_missing_uem_precision_verified"] = _refused(
                lambda: upload_dual_to_forge({k: v for k, v in fake_res.items() if k != "uem_precision_verified"},
                                             out_json=outj, task_id="REGIME-B-selftest", stage="exp",
                                             mode="disabled", run_dir=Path(td)),
                RuntimeError, expect="no key-bound uem_precision_verified")
            # audit #73 (P1): config / governance manifest SHA must equal the pre-eval provenance SHA at upload
            checks["upload_refuses_config_manifest_sha_discordance"] = _refused(
                lambda: upload_dual_to_forge(dict(fake_res, config=dict(fake_res["config"], manifest_sha256="0" * 64)),
                                             out_json=outj, task_id="REGIME-B-selftest", stage="exp",
                                             mode="disabled", run_dir=Path(td)),
                RuntimeError, expect="discordance")
            checks["upload_refuses_governance_manifest_sha_discordance"] = _refused(
                lambda: upload_dual_to_forge(dict(fake_res, governance={"tier": "EXPLORE", "manifest_sha256": "0" * 64}),
                                             out_json=outj, task_id="REGIME-B-selftest", stage="exp",
                                             mode="disabled", run_dir=Path(td)),
                RuntimeError, expect="discordance")
            no_sha = dict(fake_res, provenance_before_eval={k: v for k, v in fake_res["provenance_before_eval"].items()
                                                            if k != "script_sha256"})
            checks["upload_refuses_missing_pre_eval_script_sha"] = _refused(
                lambda: upload_dual_to_forge(no_sha, out_json=outj, task_id="REGIME-B-selftest", stage="exp",
                                             mode="disabled", run_dir=Path(td)),
                RuntimeError, expect="no script_sha256 captured before evaluation")
            orig_vh = tr._load_verify_hashes

            class _BadVH:
                @staticmethod
                def verify(repo: Path) -> tuple[bool, list[str]]:
                    return False, ["synthetic: manifests/ changed mid-run"]
            tr._load_verify_hashes = lambda: _BadVH  # type: ignore[assignment]  # noqa: E731
            try:
                checks["upload_refuses_verify_fail_after_eval"] = _refused(
                    lambda: upload_dual_to_forge(fake_res, out_json=outj, task_id="REGIME-B-selftest", stage="exp",
                                                 mode="disabled", run_dir=Path(td)),
                    RuntimeError, expect="verify_hashes fails at upload")
            finally:
                tr._load_verify_hashes = orig_vh
            bad_man = dict(fake_res, provenance_before_eval=dict(fake_res["provenance_before_eval"],
                                                                 manifest_sha256="0" * 64))
            checks["upload_refuses_manifest_changed"] = _refused(
                lambda: upload_dual_to_forge(bad_man, out_json=outj, task_id="REGIME-B-selftest", stage="exp",
                                             mode="disabled", run_dir=Path(td)),
                RuntimeError, expect="changed between evaluation and upload")
    finally:
        tr.git_state = orig_gs

    checks = {k: bool(v) for k, v in checks.items()}
    good = all(checks.values())
    print(json.dumps({"v2_traincal_regime_self_test": "PASS" if good else "FAIL", "n_checks": len(checks), **checks}, indent=2))
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p_cal = sub.add_parser("calibrate", help="Freeze operational thresh_p strictly on frozen TRAIN-CAL-v1")
    p_cal.add_argument("--methods", nargs="+", default=["uem", "e02_flowclas_raw", "e03_flowclas_sam", "e05_fisher"],
                       choices=VALID_METHODS)
    p_cal.add_argument("--n-boot", type=int, default=N_BOOT)
    p_cal.add_argument("--out-json", type=Path, required=True)

    p_ver = sub.add_parser("verify-calibration",
                           help="Recompute thresholds from the DEC-010 pinned slots and compare to the frozen bundle")
    p_ver.add_argument("--methods", nargs="+", default=list(VALID_METHODS), choices=VALID_METHODS)
    p_ver.add_argument("--out-json", type=Path, required=True)

    p_ev = sub.add_parser("evaluate", help="Dual-regime (a official + b frozen TRAIN-CAL) evaluation")
    p_ev.add_argument("--split", required=True, choices=sorted(SPLIT_SPECS))
    p_ev.add_argument("--method", required=True, choices=VALID_METHODS)
    p_ev.add_argument("--calibration-json", type=Path, default=WS / FROZEN_CALIBRATION,
                      help=f"only the frozen DEC-010 bundle ({FROZEN_CALIBRATION}, sha256 "
                           f"{FROZEN_CALIBRATION_SHA256[:12]}) is accepted")
    p_ev.add_argument("--n-boot", type=int, default=N_BOOT)
    p_ev.add_argument("--print-config-hash", action="store_true",
                      help="Print canonical config + sha256 for prospective CONFIRM registration (no evaluation)")
    p_ev.add_argument("--out-json", type=Path, default=None)
    p_ev.add_argument("--task-id", type=str, default=None, help="If set, log dual-regime run to CoreWeave Forge")
    p_ev.add_argument("--stage", default="exp", choices=("smoke", "debug", "exp"))
    p_ev.add_argument("--mode", default="disabled", choices=("online", "offline", "disabled"))
    p_ev.add_argument("--group", default="V2-02-complementarity")
    p_ev.add_argument("--agent", default="gemini")
    p_ev.add_argument("--clean-wait-min", type=float, default=5.0)

    args = ap.parse_args()
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    if args.self_test:
        return _self_test()
    if args.cmd == "calibrate":
        results = {}
        for m in args.methods:
            print(f"[v2_traincal_regime] calibrating {m} on frozen TRAIN-CAL-v1...", flush=True)
            results[m] = calibrate_on_traincal(m, n_boot=args.n_boot)
            print(f"  -> {m}: frozen_thresh_p={results[m]['frozen_thresh_p']:.6f} "
                  f"AP={results[m]['traincal_metrics']['AP']:.4f} "
                  f"f1_mean={results[m]['traincal_metrics']['f1_mean']:.4f} "
                  f"fp/f={results[m]['traincal_metrics']['fp_per_frame']:.3f} "
                  f"npz_verified={results[m]['n_npz_sha_verified_at_read']} ({results[m]['wall_s']}s)", flush=True)
        payload = {
            "schema": "roadobs.traincal_calibration_bundle/v2",
            "decision": "DEC-010",
            "threshold_rule": THRESHOLD_RULE,
            "e05_fisher_spec": E05_FISHER_SPEC,
            "validity_disclosure": VALIDITY_DISCLOSURE,
            "script_sha256": SCRIPT_SHA256_AT_IMPORT,
            "methods": results,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[v2_traincal_regime] wrote {args.out_json}", flush=True)
        return 0
    if args.cmd == "verify-calibration":
        rep = verify_frozen_calibration(args.methods)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in rep.items() if k != "methods"}, indent=2), flush=True)
        return 0 if rep["all_equal"] else 1
    if args.cmd == "evaluate":
        if args.print_config_hash:
            from roadobs.governance import config_sha256

            cfg, _, _, _, _ = build_eval_config(args.split, args.method, args.calibration_json)
            print(json.dumps({"config": cfg, "config_sha256": config_sha256(cfg)}, indent=2))
            return 0
        if args.out_json is None:
            ap.error("--out-json is required unless --print-config-hash is set")
        res = evaluate_dual_regime(
            args.split,
            args.method,
            args.calibration_json,
            n_boot=args.n_boot,
            require_clean=bool(args.task_id) and args.stage == "exp" and args.mode != "disabled",
            clean_wait_min=args.clean_wait_min,
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        if args.task_id:
            rid = upload_dual_to_forge(
                res,
                out_json=args.out_json,
                task_id=args.task_id,
                stage=args.stage,
                mode=args.mode,
                group=args.group,
                agent=args.agent,
            )
            res["forge_run_id"] = rid
            args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        ma, mb = res["regime_a_official"]["metrics"], res["regime_b_operational"]["metrics"]
        print(json.dumps({
            "split": args.split,
            "method": args.method,
            "thresh_a": round(ma["thresh_p"], 5),
            "thresh_b_frozen": round(mb["thresh_p"], 5),
            "AP": round(ma["AP"], 4),
            "f1_a": round(ma["f1_mean"], 4),
            "f1_b": round(mb["f1_mean"], 4),
            "df1_pp": round(100.0 * (mb["f1_mean"] - ma["f1_mean"]), 2),
            "rec50_256_a": round(ma["recall_bin_50_256"], 4),
            "rec50_256_b": round(mb["recall_bin_50_256"], 4),
            "fp_a": round(ma["fp_per_frame"], 3),
            "fp_b": round(mb["fp_per_frame"], 3),
            "n_npz_sha_verified_at_read": res["n_npz_sha_verified_at_read"],
            "forge_run_id": res.get("forge_run_id"),
        }, indent=2), flush=True)
        return 0
    ap.error("choose --self-test, calibrate, or evaluate")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
