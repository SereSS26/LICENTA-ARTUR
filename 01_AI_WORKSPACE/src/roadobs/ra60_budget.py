"""Shared budget guard for every trained model scored on a budgeted real split (audit #78 corr. 1, 2, 5).

One module, called by the Tiny RGB evaluator today and by the H1 / H2 evaluators (and any script that scores
RA-classic-60 or LaF with a *trained* model) before the first H1 number:

* ``verify_registry_entry`` — the global RA-60 registry (cap 3). ``entry["version"] == position`` for every entry,
  the consumed v1 / v2 entries are pinned by canonical SHA-256 in this file, and **every** unconsumed matching
  entry needs a validated positive control, whatever its position (closes the positional loophole of
  ``idx >= 3``).
* ``verify_gate_positive_control`` — the verdict is recomputed from the numbers (never trusted from the JSON
  flag), the planted model must be competent (COCO hit rate and clean-road FP fixed below, before any planted
  model exists), the JSON is bound to an existing planted checkpoint by SHA, its ``train_cfg.planted_shortcut``
  names a spec that was committed in this file at the checkpoint's ``worker_git_sha`` (spec before training),
  and the control ran with the same ``script_sha256``, thresholds, seeds and clean / COCO val-set digests as the
  gate being unlocked, online in Forge, from a clean worker.
* ``require_train_cfg`` / ``requires_n3`` / ``verify_null_control_pass`` — moved here unchanged in behaviour.
* ``guard_budgeted_dirty`` — ``--allow-dirty`` is refused on budgeted splits outside self-test (self-test =
  Forge ``disabled`` and a registry other than the real one).
* ``open_budgeted_scoring`` (audit #79 corr. 1) — the **only** entry point for a trained model on RA-60 / LaF-229:
  Forge online, clean tree, current queue job, registry at HEAD with the pins of this module, caller-supplied
  registry / pins / hooks refused, ``O_EXCL`` claim per (ckpt, cfg) before the first label; on LaF-229 the same
  checkpoint must hold a consumed RA-60 version with ``kill_gate == "PASS"`` and its RA-60 claim (P3-6).

Self-test: ``python -m roadobs.ra60_budget`` (CPU, no torch, no data reads).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

WS = Path(__file__).resolve().parents[2]
RA60_VERSIONS_FILE = WS / "configs" / "method" / "tiny_rgb_ra60_versions.json"
RA60_MAX_VERSIONS = 3
NULL_CONTROL_SCHEMA = "roadobs.tiny_rgb_null_control/v1"
MODULE_REL = "src/roadobs/ra60_budget.py"

# AMD-V2-S2-TINY-01 §(c) shortcut rule (same constants as v2_tiny_rgb_null_control.shortcut_verdict).
SHORTCUT_ABS_MAX = 0.10
SHORTCUT_REL_MAX = 0.25

# Audit #78 corr. 1: canonical SHA-256 (json.dumps sort_keys, separators (",", ":"), ensure_ascii False) of the
# consumed registry entries, pinned before any H1 / H2 entry exists. Any edit / reorder / insertion before them
# breaks the pin and refuses the whole registry.
PINNED_CONSUMED_ENTRY_SHA256: dict[int, str] = {
    1: "fc011e7307bcb0c2f8e2f5da6634d4cb9bf2cd4fe153e8e83b4260ec5e373118",
    2: "01f94833439c2e4b4a7cc5e482f339f0eddd124e89eb02082fa0e48d23be7c59",
}

# Audit #78 corr. 2: competence of the planted-shortcut model, fixed before any planted model is trained.
# A dead model (COCO hit 0) and an always-on model (FP on every clean road frame) are both refused.
PC_MIN_COCO_HIT_RATE = 0.50
PC_MAX_CLEAN_FP_PER_FRAME = 0.50
PC_MAX_CLEAN_FRAC_FRAMES_WITH_FP = 0.50
PC_PARITY_CFG_KEYS = ("val_seed", "n1_seed", "n_val")
PC_PARITY_SET_KEYS = ("coco", "clean", "n1_base")   # n1_base: audit #79 corr. 3

# Planted-shortcut specs. A planted checkpoint is accepted only if its train_cfg.planted_shortcut.spec is listed
# here AND this file at the checkpoint's worker_git_sha already contained the spec id (spec committed before the
# training run). Adding a spec = a commit before training, never after.
PLANTED_SHORTCUT_SPECS: dict[str, dict[str, Any]] = {
    "ring2px_const_v1": {
        "amd": "AMD-V2-S2-H1-01 (f)",
        "cue": "constant 2 px ring (value fixed in the generator) around a fraction of training pastes, binary alpha",
        "train_cue_frac": 0.5,
        "control": "n1",
        "control_variant": "N1 road patches carry the same 2 px ring; COCO / clean passes carry no cue",
    },
    "h1_input_ring2px_v1": {
        "amd": "AMD-V2-S2-H1-01-ADD1 (corr. 4)",
        "cue": "H1 input-space cue injected at load time: the |q_U - q_F| channel is set to 1.0 on a 2 px ring just "
               "outside the paste mask, on 50 % of TRAIN-FIT-H1 pastes (fixed per-paste coin, seed 20261229)",
        "train_cue_frac": 0.5,
        "control": "n1",
        "control_variant": "the same ring injected around the N1 road patches of the cached N1-VAL frames; the COCO "
                           "(TRAIN-VAL) and clean passes carry no cue; zero extra expert runs, zero extra disk",
    },
}

BUDGETED_SPLITS = frozenset({"RA-classic-60", "LaF-train-G2-stride5-229"})
# Frozen 0-parameter baselines that may score a budgeted split without the registry (scripts/v2_traincal_regime.py
# VALID_METHODS at 715ffa8). A trained method (E12 / E24 / E28) added there is refused: it must go through
# verify_registry_entry in its own evaluator. Extending this set is a visible edit of the gate module.
FROZEN_BASELINE_METHODS = frozenset({"uem", "uem_tf32", "e02_flowclas_raw", "e03_flowclas_sam", "e05_fisher",
                                     "e05_fisher_tf32"})

_FORGE_ID_RE = re.compile(r"^[a-z0-9]{8}$")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


def canonical_entry_sha256(entry: dict[str, Any]) -> str:
    return sha256_bytes(json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _read_once(p: Path, what: str) -> bytes:
    from roadobs.cache_io import read_regular_bytes

    return read_regular_bytes(Path(p), what)


def _abs(p: str | Path) -> Path:
    q = Path(str(p))
    return q if q.is_absolute() else WS / q


# ----------------------------------------------------------------------------- train_cfg / N3 (moved, unchanged)
def requires_n3(train_cfg: dict[str, Any] | None) -> bool:
    """N3 is mandatory when the training generator contains N1 negatives or Cityscapes positives (N1/N2 in-generator)."""
    tc = train_cfg or {}
    return float(tc.get("n1_neg_prob", 0.0) or 0.0) > 0.0 or float(tc.get("cs_obj_prob", 0.0) or 0.0) > 0.0


def require_train_cfg(sd: dict[str, Any]) -> dict[str, Any]:
    """Audit #77 corr. 4: on a budgeted split a checkpoint without a non-empty ``train_cfg`` is REFUSED."""
    tc = sd.get("train_cfg") if isinstance(sd, dict) else None
    if not isinstance(tc, dict) or not tc:
        raise ValueError("audit #77 corr. 4: checkpoint has no train_cfg; the null-control gate cannot be derived; "
                         "RA-60 REFUSED")
    return tc


def shortcut_from_numbers(hit_rate: Any, coco_hit_rate: Any) -> bool:
    """Recompute the §(c) verdict from the two rates (non-finite / COCO <= 0 => shortcut, as in shortcut_verdict)."""
    h = float(hit_rate) if hit_rate is not None else float("nan")
    c = float(coco_hit_rate) if coco_hit_rate is not None else float("nan")
    if not math.isfinite(h) or h > SHORTCUT_ABS_MAX:
        return True
    if not math.isfinite(c) or c <= 0.0:
        return True
    return h > SHORTCUT_REL_MAX * c


def _limits_ok(v: dict[str, Any]) -> bool:
    return (float(v.get("abs_limit", float("nan"))) == SHORTCUT_ABS_MAX
            and float(v.get("rel_limit", float("nan"))) == SHORTCUT_REL_MAX)


def verify_null_control_pass(null_json: Path, expected_ckpt_sha: str, *, require_n3: bool = False) -> dict[str, Any]:
    """AMD-V2-S2-TINY-01 §(c): a verified PASS null-control JSON for the exact checkpoint (N1, and N3 if present)."""
    data = _read_once(null_json, "null_control_json")
    jsha = sha256_bytes(data)
    doc = json.loads(data.decode("utf-8"))
    if doc.get("schema") != NULL_CONTROL_SCHEMA:
        raise ValueError(f"null-control JSON schema invalid: {doc.get('schema')!r}")
    if doc.get("ckpt_sha256") != expected_ckpt_sha:
        raise ValueError(f"null-control ckpt_sha256 {str(doc.get('ckpt_sha256'))[:12]} != {expected_ckpt_sha[:12]}")
    v = doc.get("verdict") or {}
    n1 = float(v.get("n1_hit_rate", float("nan")))
    coco = float(v.get("coco_hit_rate", float("nan")))
    if (v.get("verdict") != "PASS" or v.get("is_shortcut") is not False or shortcut_from_numbers(n1, coco)):
        raise ValueError(f"AMD-V2-S2-TINY-01 §(c): checkpoint failed N1 anti-shortcut gate ({v}); RA-60 REFUSED")
    v3 = doc.get("verdict_n3")
    gate = doc.get("gate_ra60")
    if v3 is not None:
        n3 = v3.get("n1_hit_rate")   # shortcut_verdict's generic key (N3 hit rate here)
        if (v3.get("control") != "n3" or v3.get("verdict") != "PASS" or v3.get("is_shortcut") is not False
                or shortcut_from_numbers(n3, coco)):
            raise ValueError(f"N3 codec-fingerprint gate failed ({v3}); RA-60 REFUSED")
    if gate is not None and gate != "PASS":
        raise ValueError(f"null-control gate_ra60={gate!r}; RA-60 REFUSED")
    if require_n3 and (v3 is None or gate != "PASS"):
        raise ValueError("N3 null control is mandatory for checkpoints trained with N1 negatives / CS positives "
                         "(N1/N2 are in-generator); run v2_tiny_rgb_null_control.py --with-n3; RA-60 REFUSED")
    nj = Path(null_json)
    return {
        "n3_hit_rate": float(v3["n1_hit_rate"]) if v3 is not None else None,
        "gate_ra60": gate,
        "require_n3": bool(require_n3),
        "json": str(nj.relative_to(WS)) if nj.is_relative_to(WS) else str(nj),
        "sha256": jsha,
        "forge_run_id": doc.get("forge_run_id"),
        "n1_hit_rate": n1,
        "coco_hit_rate": coco,
        "n1_over_coco": n1 / coco,
        "doc": doc,
    }


# ----------------------------------------------------------------------------- positive control (corr. 2)
def _default_ckpt_loader(data: bytes) -> dict[str, Any]:
    import io

    import torch

    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)


def _default_commit_has_spec(git_sha: str, spec_id: str) -> bool:
    """True iff ``git_sha`` is an ancestor of HEAD and this module at ``git_sha`` already listed ``spec_id``."""
    if not re.fullmatch(r"[0-9a-f]{40}", str(git_sha or "")):
        return False
    anc = subprocess.run(["git", "-C", str(WS), "merge-base", "--is-ancestor", git_sha, "HEAD"],
                         capture_output=True, check=False)
    if anc.returncode != 0:
        return False
    # "./" = relative to WS: the git root is the parent of 01_AI_WORKSPACE (iter #79 fix, caught on real history)
    show = subprocess.run(["git", "-C", str(WS), "show", f"{git_sha}:./{MODULE_REL}"],
                          capture_output=True, text=True, check=False)
    if show.returncode != 0:
        return False
    # audit #79 corr. 3: parse the spec table with ast at git_sha (a string match would accept a spec edited after
    # training); the definition at git_sha must equal the current one, field by field.
    specs = specs_from_source(show.stdout)
    return specs is not None and spec_id in specs and specs[spec_id] == PLANTED_SHORTCUT_SPECS.get(spec_id)


def specs_from_source(src: str) -> dict[str, Any] | None:
    """``PLANTED_SHORTCUT_SPECS`` literal parsed with ``ast`` from a module source (None if absent / not literal)."""
    import ast

    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for node in tree.body:
        tgt = node.target if isinstance(node, ast.AnnAssign) else (
            node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None)
        if isinstance(tgt, ast.Name) and tgt.id == "PLANTED_SHORTCUT_SPECS" and node.value is not None:
            try:
                val = ast.literal_eval(node.value)
            except ValueError:
                return None
            return val if isinstance(val, dict) else None
    return None


def _forge_clean_online(doc: dict[str, Any], what: str) -> None:
    if doc.get("forge_mode") != "online" or not _FORGE_ID_RE.fullmatch(str(doc.get("forge_run_id") or "")):
        raise ValueError(f"{what}: must be logged online in Forge (forge_mode={doc.get('forge_mode')!r}, "
                         f"forge_run_id={doc.get('forge_run_id')!r}); RA-60 REFUSED")
    if doc.get("worker_git_clean") is not True or not re.fullmatch(r"[0-9a-f]{40}", str(doc.get("worker_git_sha"))):
        raise ValueError(f"{what}: worker tree must be clean with a full git sha; RA-60 REFUSED")


def verify_gate_positive_control(entry: dict[str, Any], evaluated_ckpt_sha: str, gate_doc: dict[str, Any], *,
                                 ckpt_loader: Callable[[bytes], dict[str, Any]] = _default_ckpt_loader,
                                 commit_has_spec: Callable[[str, str], bool] = _default_commit_has_spec,
                                 ) -> dict[str, Any]:
    """Audit #78 corr. 2: the gate that unlocks this entry caught a planted shortcut on a competent planted model.

    ``entry["gate_positive_control"] = {control, json, json_sha256, planted_ckpt_path}``; ``gate_doc`` is the
    already-verified null-control JSON of the evaluated checkpoint (the gate being unlocked).
    """
    pc = entry.get("gate_positive_control")
    if not isinstance(pc, dict):
        raise ValueError("audit #77 corr. 2: RA-60 version lacks gate_positive_control (gate never caught a "
                         "planted shortcut); RA-60 REFUSED")
    ctrl = str(pc.get("control"))
    key = {"n1": "verdict", "n3": "verdict_n3"}.get(ctrl)
    if key is None:
        raise ValueError(f"gate_positive_control.control must be 'n1' or 'n3', got {ctrl!r}")
    data = _read_once(_abs(pc.get("json", "")), "gate_positive_control_json")
    if sha256_bytes(data) != pc.get("json_sha256"):
        raise ValueError("gate_positive_control json_sha256 mismatch; RA-60 REFUSED")
    doc = json.loads(data.decode("utf-8"))
    if doc.get("schema") != NULL_CONTROL_SCHEMA or gate_doc.get("schema") != NULL_CONTROL_SCHEMA:
        raise ValueError(f"gate_positive_control schema invalid: {doc.get('schema')!r}")
    planted_sha = doc.get("ckpt_sha256")
    if planted_sha == evaluated_ckpt_sha:
        raise ValueError("gate_positive_control must come from the planted-shortcut checkpoint, not the evaluated one")

    # (i) bind to an existing planted checkpoint (SHA) whose train_cfg names a spec committed before training
    ck_bytes = _read_once(_abs(pc.get("planted_ckpt_path", "")), "planted_ckpt")
    if sha256_bytes(ck_bytes) != planted_sha:
        raise ValueError("planted checkpoint SHA != positive-control JSON ckpt_sha256; RA-60 REFUSED")
    sd = ckpt_loader(ck_bytes)
    ps = (require_train_cfg(sd)).get("planted_shortcut")
    spec_id = ps.get("spec") if isinstance(ps, dict) else None
    if spec_id not in PLANTED_SHORTCUT_SPECS:
        raise ValueError(f"planted checkpoint train_cfg.planted_shortcut.spec={spec_id!r} not a registered spec; "
                         "RA-60 REFUSED")
    if PLANTED_SHORTCUT_SPECS[spec_id]["control"] != ctrl:
        raise ValueError(f"spec {spec_id} is validated by {PLANTED_SHORTCUT_SPECS[spec_id]['control']!r}, "
                         f"not {ctrl!r}; RA-60 REFUSED")
    if not commit_has_spec(str(sd.get("worker_git_sha") or ""), spec_id):
        raise ValueError(f"planted spec {spec_id} was not committed in {MODULE_REL} at the checkpoint's "
                         f"worker_git_sha {str(sd.get('worker_git_sha'))[:12]} (spec must precede training)")
    # audit #79 corr. 3: the planted training itself ran from a clean tree, online in Forge
    _forge_clean_online(sd, "planted training checkpoint")
    # audit #79 corr. 3: the positive control injected the spec's cue on the N1 pass; the gate injected nothing
    cue = doc.get("planted_cue") or {}
    if (cue.get("spec") != spec_id or cue.get("pass") != ctrl or cue.get("injected") is not True
            or not (isinstance(cue.get("n_injected"), int) and cue["n_injected"] > 0)):
        raise ValueError(f"positive control does not record the injected {spec_id} cue on the {ctrl} pass "
                         f"({cue}); RA-60 REFUSED")
    gcue = gate_doc.get("planted_cue")
    if gcue is not None and (gcue.get("injected") is not False or gcue.get("n_injected") not in (0, None)):
        raise ValueError(f"the gate null control injected a planted cue ({gcue}); RA-60 REFUSED")

    # (ii) recompute the verdict from the numbers; the named control must flag the planted cue
    base = doc.get("verdict") or {}
    v = doc.get(key) or {}
    coco = base.get("coco_hit_rate")
    hit = v.get("n1_hit_rate")
    if not shortcut_from_numbers(hit, coco) or v.get("is_shortcut") is not True:
        raise ValueError(f"gate {ctrl} did NOT flag the planted shortcut (recomputed from hit={hit}, coco={coco}); "
                         "the gate is non-informative; RA-60 REFUSED")

    # (iii) competence of the planted model: neither dead nor always-on
    summ = doc.get("summary") or {}
    coco_f = float(coco) if coco is not None else float("nan")
    cfp = float(summ.get("clean_fp_outside_per_frame", float("nan")))
    cfrac = float(summ.get("clean_frac_frames_with_fp", float("nan")))
    if not (math.isfinite(coco_f) and coco_f >= PC_MIN_COCO_HIT_RATE):
        raise ValueError(f"planted model not competent: COCO hit {coco} < {PC_MIN_COCO_HIT_RATE}; RA-60 REFUSED")
    if not (math.isfinite(cfp) and cfp <= PC_MAX_CLEAN_FP_PER_FRAME
            and math.isfinite(cfrac) and cfrac <= PC_MAX_CLEAN_FRAC_FRAMES_WITH_FP):
        raise ValueError(f"planted model not competent: clean FP/frame {cfp}, frac frames with FP {cfrac}; "
                         "RA-60 REFUSED")

    # (iv) same control: script, thresholds, seeds, clean / COCO val-set digests; Forge online + clean worker
    if doc.get("script_sha256") != gate_doc.get("script_sha256") or not doc.get("script_sha256"):
        raise ValueError("positive control ran a different null-control script than the gate; RA-60 REFUSED")
    if not (_limits_ok(base) and _limits_ok(v) and _limits_ok(gate_doc.get("verdict") or {})):
        raise ValueError("positive control / gate thresholds differ from §(c) (0.10, 0.25); RA-60 REFUSED")
    for k in PC_PARITY_CFG_KEYS:
        if (doc.get("cfg") or {}).get(k) != (gate_doc.get("cfg") or {}).get(k):
            raise ValueError(f"positive control cfg.{k} differs from the gate; RA-60 REFUSED")
    for k in PC_PARITY_SET_KEYS:
        a = (doc.get("set_digests") or {}).get(k)
        if not a or a != (gate_doc.get("set_digests") or {}).get(k):
            raise ValueError(f"positive control set_digests.{k} differs from the gate (val_set parity); RA-60 REFUSED")
    _forge_clean_online(doc, "positive control")
    _forge_clean_online(gate_doc, "gate null control")
    return {"control": ctrl, "json": str(pc.get("json")), "json_sha256": pc.get("json_sha256"),
            "planted_ckpt_sha256": planted_sha, "planted_spec": spec_id, "planted_hit_rate": float(hit),
            "planted_coco_hit_rate": coco_f, "planted_clean_fp_per_frame": cfp,
            "positive_control_forge_run": doc.get("forge_run_id")}


# ----------------------------------------------------------------------------- registry (corr. 1)
def load_registry(versions_path: Path = RA60_VERSIONS_FILE, *,
                  pinned: dict[int, str] = PINNED_CONSUMED_ENTRY_SHA256) -> tuple[dict[str, Any], str]:
    return _parse_registry(_read_once(versions_path, "ra60_versions"), pinned=pinned)


def _parse_registry(data: bytes, *, pinned: dict[int, str] = PINNED_CONSUMED_ENTRY_SHA256
                    ) -> tuple[dict[str, Any], str]:
    doc = json.loads(data.decode("utf-8"))
    versions = doc.get("versions")
    if not isinstance(versions, list) or len(versions) > RA60_MAX_VERSIONS:
        raise ValueError(f"RA-60 version registry exceeds cap {RA60_MAX_VERSIONS}: "
                         f"{len(versions) if isinstance(versions, list) else versions}")
    for idx, entry in enumerate(versions, start=1):
        if not isinstance(entry, dict) or entry.get("version") != idx:
            raise ValueError(f"RA-60 registry entry at position {idx} has version "
                             f"{entry.get('version') if isinstance(entry, dict) else entry!r} (must equal position)")
    for idx, want in pinned.items():
        if idx > len(versions) or canonical_entry_sha256(versions[idx - 1]) != want:
            raise ValueError(f"RA-60 registry: consumed entry v{idx} does not match its pinned SHA-256 "
                             "(edited, reordered or displaced); registry REFUSED")
    return doc, sha256_bytes(data)


def verify_registry_entry(ckpt_sha: str, cfg_sha: str, gate_doc: dict[str, Any] | None,
                          versions_path: Path = RA60_VERSIONS_FILE, *,
                          pinned: dict[int, str] = PINNED_CONSUMED_ENTRY_SHA256, **pc_kw: Any) -> dict[str, Any]:
    """Max 3 pre-committed versions; the matching entry must be unconsumed and carry a validated positive control."""
    doc, reg_sha = load_registry(versions_path, pinned=pinned)
    return _match_registry_entry(doc, reg_sha, ckpt_sha, cfg_sha, gate_doc, str(versions_path), pinned=pinned,
                                 **pc_kw)


def _match_registry_entry(doc: dict[str, Any], reg_sha: str, ckpt_sha: str, cfg_sha: str,
                          gate_doc: dict[str, Any] | None, where: str, *, pinned: dict[int, str],
                          **pc_kw: Any) -> dict[str, Any]:
    for idx, entry in enumerate(doc["versions"], start=1):
        if entry.get("ckpt_sha256") == ckpt_sha and entry.get("config_sha256") == cfg_sha:
            if entry.get("status") == "consumed" or entry.get("result_forge_run") or idx in pinned:
                raise ValueError(f"AMD-V2-S2-TINY-01 §(b)1: RA-60 version {idx} already consumed; RA-60 REFUSED")
            if gate_doc is None:
                raise ValueError("RA-60 version needs the verified gate null-control JSON; RA-60 REFUSED")
            pcv = verify_gate_positive_control(entry, ckpt_sha, gate_doc, **pc_kw)
            return {"version_index": idx, "max_versions": RA60_MAX_VERSIONS, "registry_sha256": reg_sha,
                    "entry": entry, "gate_positive_control": pcv}
    raise ValueError(f"AMD-V2-S2-TINY-01 §(b)1: RA-60 version (ckpt={ckpt_sha[:12]}, cfg={cfg_sha[:12]}) "
                     f"is not pre-registered in {where}")


# ----------------------------------------------------------------------------- dirty guard (corr. 5)
def guard_budgeted_dirty(split: str, *, allow_dirty: bool, mode: str, registry_path: Path) -> None:
    """``allow_dirty`` on a budgeted split is a self-test only: Forge disabled and a non-real registry."""
    if split not in BUDGETED_SPLITS or not allow_dirty:
        return
    if mode != "disabled" or Path(registry_path).resolve() == RA60_VERSIONS_FILE.resolve():
        raise ValueError(f"audit #78 corr. 5: --allow-dirty refused on budgeted split {split!r} "
                         "(only self-test: mode=disabled + temporary registry)")


def assert_frozen_baseline_on_budgeted(split: str, method: str) -> None:
    """Audit #78 corr. 5: scripts that score budgeted splits without the registry accept only frozen baselines."""
    if split in BUDGETED_SPLITS and method not in FROZEN_BASELINE_METHODS:
        raise ValueError(f"audit #78 corr. 5: method {method!r} is not a frozen 0-parameter baseline; a trained model "
                         f"on {split!r} must go through roadobs.ra60_budget.verify_registry_entry")


# ----------------------------------------------------------------------------- single entry point (audit #79 corr. 1)
RA60_VERSIONS_REL = "configs/method/tiny_rgb_ra60_versions.json"
QUEUE_ROOT = WS / "queue"
CLAIMS_ROOT = QUEUE_ROOT / "budget_claims"        # git-ignored, next to the queue; one O_EXCL file per (ckpt, cfg)
CLAIM_SCHEMA = "roadobs.budget_claim/v1"
_JOB_ID_RE = re.compile(r"^P[012]-\d{8}T\d{6}Z-[a-z0-9]+-[A-Za-z0-9._-]+$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _real_git_state() -> tuple[str, bool]:
    head = subprocess.run(["git", "-C", str(WS), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=False).stdout.strip()
    st = subprocess.run(["git", "-C", str(WS), "status", "--porcelain"], capture_output=True, text=True, check=False)
    return head, st.returncode == 0 and not st.stdout.strip()


def _registry_bytes_at_head() -> bytes:
    r = subprocess.run(["git", "-C", str(WS), "show", f"HEAD:./{RA60_VERSIONS_REL}"], capture_output=True,
                       check=False)
    if r.returncode != 0:
        raise ValueError(f"audit #79 corr. 1: cannot read {RA60_VERSIONS_REL} at HEAD; REFUSED")
    return r.stdout


def _open_budgeted(split: str, ckpt_sha: str, cfg_sha: str, gate_doc: dict[str, Any] | None, mode: str, *,
                   env: dict[str, str], git_state: tuple[str, bool], registry_bytes: Callable[[], bytes],
                   laf_check: Callable[[], dict[str, Any]] | None, queue_root: Path, claims_root: Path,
                   pinned: dict[int, str], pc_kw: dict[str, Any]) -> dict[str, Any]:
    """Implementation; the public ``open_budgeted_scoring`` fixes every argument after ``mode`` to the real ones."""
    if split not in BUDGETED_SPLITS:
        raise ValueError(f"open_budgeted_scoring: {split!r} is not a budgeted split")
    if mode != "online":
        raise ValueError(f"audit #79 corr. 1: budgeted split {split!r} requires Forge mode 'online' (got {mode!r}); "
                         "a disabled / offline score would leave no trace; REFUSED")
    head, clean = git_state
    if not clean or not re.fullmatch(r"[0-9a-f]{40}", head or ""):
        raise ValueError(f"audit #79 corr. 1: budgeted split {split!r} requires a clean git tree; REFUSED")
    job = str(env.get("ROADOBS_JOB_ID") or "")
    if (not _JOB_ID_RE.fullmatch(job) or env.get("ROADOBS_GIT_SHA") != head or env.get("ROADOBS_GIT_DIRTY") != "0"
            or not (queue_root / "running" / f"{job}.yaml").is_file()):
        raise ValueError(f"audit #79 corr. 1: budgeted split {split!r} must run as the current gpu_queue_runner job "
                         f"(ROADOBS_JOB_ID={job!r}, queue sha / clean flag / running yaml); REFUSED")
    if not (_HEX64_RE.fullmatch(str(ckpt_sha)) and _HEX64_RE.fullmatch(str(cfg_sha))):
        raise ValueError("open_budgeted_scoring: ckpt_sha / cfg_sha must be full SHA-256 hex digests")
    if split == "RA-classic-60":
        doc, reg_sha = _parse_registry(registry_bytes(), pinned=pinned)
        info = _match_registry_entry(doc, reg_sha, ckpt_sha, cfg_sha, gate_doc, f"HEAD:{RA60_VERSIONS_REL}",
                                     pinned=pinned, **pc_kw)
        info = {**info, "registry_source": f"HEAD:{RA60_VERSIONS_REL}"}
    else:
        if laf_check is None:
            raise ValueError("open_budgeted_scoring: LaF needs the governance CONFIRM registration check")
        # audit #79 P3-6: a trained model reaches its LaF slot only after its RA-60 version was consumed with
        # kill_gate PASS (registry at HEAD) and the RA-60 claim of that version exists
        doc, reg_sha = _parse_registry(registry_bytes(), pinned=pinned)
        passed = [e for e in doc["versions"] if e.get("ckpt_sha256") == ckpt_sha and e.get("status") == "consumed"
                  and e.get("kill_gate") == "PASS" and _FORGE_ID_RE.fullmatch(str(e.get("result_forge_run") or ""))]
        if not passed:
            raise ValueError(f"audit #79 P3-6: LaF slot refused: ckpt {ckpt_sha[:12]} has no consumed RA-60 version "
                             f"with kill_gate PASS in HEAD:{RA60_VERSIONS_REL}; REFUSED")
        rclaim = claims_root / "RA-classic-60" / f"{ckpt_sha}_{passed[0].get('config_sha256')}.json"
        if not rclaim.is_file():
            raise ValueError(f"audit #79 P3-6: LaF slot refused: RA-60 claim {rclaim.name} missing; REFUSED")
        info = {"governance": laf_check(), "ra60_version": passed[0].get("version"), "registry_sha256": reg_sha,
                "ra60_claim_sha256": sha256_bytes(rclaim.read_bytes())}
    # atomic claim, written before the first label of the budgeted split is read
    cdir = claims_root / split
    cdir.mkdir(parents=True, exist_ok=True)
    cpath = cdir / f"{ckpt_sha}_{cfg_sha}.json"
    rec = {"schema": CLAIM_SCHEMA, "split": split, "ckpt_sha256": ckpt_sha, "config_sha256": cfg_sha,
           "job_id": job, "git_sha": head, "forge_mode": mode, "pid": os.getpid(),
           "claimed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "version_index": info.get("version_index"), "registry_sha256": info.get("registry_sha256")}
    try:
        fd = os.open(cpath, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError:
        raise ValueError(f"audit #79 corr. 1: ({split}, ckpt {ckpt_sha[:12]}, cfg {cfg_sha[:12]}) already claimed "
                         f"({cpath}); one score per pre-registered version; REFUSED") from None
    data = json.dumps(rec, sort_keys=True, indent=2).encode("utf-8")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return {**info, "claim": {"path": str(cpath), "sha256": sha256_bytes(data), **rec}}


def open_budgeted_scoring(split: str, *, ckpt_sha: str, cfg_sha: str, mode: str,
                          gate_doc: dict[str, Any] | None = None, laf_config: dict[str, Any] | None = None,
                          laf_manifest: str | Path | None = None, **caller_supplied: Any) -> dict[str, Any]:
    """Audit #79 corr. 1: the ONLY way a trained model scores RA-classic-60 / LaF-229 (H1, H2, LaF evaluators).

    Requires Forge ``online``, a clean tree, the current ``gpu_queue_runner`` job (``ROADOBS_JOB_ID`` + its
    ``queue/running/<job>.yaml``, queue sha == HEAD), the RA-60 registry **as committed at HEAD** with the pins of
    this module (LaF: ``governance.require_registered``, also at HEAD), and writes an ``O_EXCL`` claim per
    (ckpt, cfg) before the first label. Any caller-supplied registry / pin / hook is refused.
    """
    if caller_supplied:
        raise ValueError(f"audit #79 corr. 1: caller-supplied {sorted(caller_supplied)} refused (registry, pins and "
                         "hooks are fixed in roadobs.ra60_budget); REFUSED")

    def _laf() -> dict[str, Any]:
        from roadobs import governance

        if laf_config is None:
            raise ValueError("open_budgeted_scoring: LaF-229 needs laf_config (the CONFIRM config dict)")
        rec = governance.require_registered(split, laf_config, manifest_path=laf_manifest)
        if rec.get("config_sha256") != cfg_sha or rec.get("registered") is not True:
            raise ValueError("open_budgeted_scoring: LaF config hash != cfg_sha or not registered; REFUSED")
        return rec

    return _open_budgeted(split, ckpt_sha, cfg_sha, gate_doc, mode, env=dict(os.environ),
                          git_state=_real_git_state(), registry_bytes=_registry_bytes_at_head,
                          laf_check=_laf if split != "RA-classic-60" else None, queue_root=QUEUE_ROOT,  # LaF: RA-60 PASS
                          claims_root=CLAIMS_ROOT, pinned=PINNED_CONSUMED_ENTRY_SHA256, pc_kw={})


# ----------------------------------------------------------------------------- self-test
def _raises(fn: Callable[[], Any], match: str | None = None) -> bool:
    """True iff ``fn`` raises ValueError / RuntimeError (and, if given, the message contains ``match``)."""
    try:
        fn()
    except (ValueError, RuntimeError) as e:
        return match is None or match in str(e)
    return False


def self_test() -> int:
    c: dict[str, bool] = {}
    # 0. the real registry passes the pins and the version == position rule
    real_doc, _ = load_registry()
    c["real_registry_pins_ok"] = [e["version"] for e in real_doc["versions"]] == [1, 2]
    c["real_registry_v1_v2_refused"] = all(
        _raises(lambda e=e: verify_registry_entry(e["ckpt_sha256"], e["config_sha256"], {}))
        for e in real_doc["versions"])
    with tempfile.TemporaryDirectory(dir="/var/tmp") as td:
        tdp = Path(td)
        old = [dict(e) for e in real_doc["versions"]]
        ev_sha = "e" * 64
        planted_bytes = b"planted-ckpt-bytes"
        planted_sha = sha256_bytes(planted_bytes)
        (tdp / "planted.pt").write_bytes(planted_bytes)
        good_sd = {"train_cfg": {"planted_shortcut": {"spec": "ring2px_const_v1"}}, "worker_git_sha": "a" * 40,
                   "worker_git_clean": True, "forge_mode": "online", "forge_run_id": "plnt0001"}
        sd_box: dict[str, Any] = {"sd": good_sd}
        kw = {"ckpt_loader": lambda _b: sd_box["sd"], "commit_has_spec": lambda sha, spec: sha == "a" * 40}
        lim = {"abs_limit": SHORTCUT_ABS_MAX, "rel_limit": SHORTCUT_REL_MAX}
        gate_doc = {"schema": NULL_CONTROL_SCHEMA, "ckpt_sha256": ev_sha, "script_sha256": "s" * 64,
                    "cfg": {"val_seed": 1, "n1_seed": 2, "n_val": 296},
                    "set_digests": {"coco": "C", "clean": "K", "n1_base": "B"},
                    "planted_cue": {"injected": False, "n_injected": 0},
                    "verdict": {"verdict": "PASS", "is_shortcut": False, "n1_hit_rate": 0.02,
                                "coco_hit_rate": 0.9, **lim},
                    "forge_mode": "online", "forge_run_id": "abcd1234", "worker_git_clean": True,
                    "worker_git_sha": "b" * 40}
        pc_doc = {**gate_doc, "ckpt_sha256": planted_sha, "forge_run_id": "wxyz5678",
                  "verdict": {"verdict": "SHORTCUT_FAIL", "is_shortcut": True, "n1_hit_rate": 0.60,
                              "coco_hit_rate": 0.85, **lim},
                  "summary": {"clean_fp_outside_per_frame": 0.10, "clean_frac_frames_with_fp": 0.08},
                  "planted_cue": {"spec": "ring2px_const_v1", "pass": "n1", "injected": True, "n_injected": 296}}

        def _pcj(name: str, d: dict[str, Any]) -> dict[str, Any]:
            p = tdp / f"{name}.json"
            p.write_text(json.dumps(d), encoding="utf-8")
            return {"gate_positive_control": {"control": "n1", "json": str(p), "json_sha256": sha256_file(p),
                                              "planted_ckpt_path": str(tdp / "planted.pt")}}

        def _reg(entries: list[dict[str, Any]], name: str = "reg") -> Path:
            p = tdp / f"{name}.json"
            p.write_text(json.dumps({"versions": entries}), encoding="utf-8")
            return p

        def _v3(extra: dict[str, Any]) -> Path:
            return _reg(old + [{"version": 3, "ckpt_sha256": ev_sha, "config_sha256": "x", **extra}])

        def _ok(path: Path, gd: dict[str, Any] = gate_doc) -> dict[str, Any]:
            return verify_registry_entry(ev_sha, "x", gd, path, **kw)

        good = _pcj("good", pc_doc)
        c["valid_positive_control_accepted"] = _ok(_v3(good))["gate_positive_control"]["planted_spec"] == \
            "ring2px_const_v1"
        # corr. 1: positional loophole — a new entry inserted at position 1 / 2, or version != position
        c["insert_at_position1_refused"] = _raises(lambda: _ok(_reg(
            [{"version": 1, "ckpt_sha256": ev_sha, "config_sha256": "x"}] + [dict(e, version=i + 2)
                                                                             for i, e in enumerate(old)])), "pinned SHA-256")
        c["unconsumed_at_pos1_without_pc_refused"] = _raises(lambda: verify_registry_entry(
            ev_sha, "x", gate_doc, _reg([{"version": 1, "ckpt_sha256": ev_sha, "config_sha256": "x"}]), pinned={},
            **kw), "lacks gate_positive_control")
        c["version_ne_position_refused"] = _raises(lambda: _ok(_reg(old + [{"version": 4, "ckpt_sha256": ev_sha,
                                                                             "config_sha256": "x", **good}])))
        c["edited_consumed_entry_refused"] = _raises(lambda: _ok(_reg([dict(old[0], kill_gate="PASS"), old[1],
                                                                       {"version": 3, "ckpt_sha256": ev_sha,
                                                                        "config_sha256": "x", **good}])))
        c["cap_gt3_refused"] = _raises(lambda: _ok(_reg(old + [{"version": 3}, {"version": 4}])))
        c["missing_pc_refused"] = _raises(lambda: _ok(_v3({})))
        c["missing_gate_doc_refused"] = _raises(lambda: verify_registry_entry(ev_sha, "x", None, _v3(good), **kw))
        # corr. 2: verdict recomputed, competence, binding, parity, Forge
        c["flag_true_but_numbers_pass_refused"] = _raises(lambda: _ok(_v3(_pcj("liar", {
            **pc_doc, "verdict": {**pc_doc["verdict"], "n1_hit_rate": 0.02}}))), "did NOT flag")
        c["dead_model_refused"] = _raises(lambda: _ok(_v3(_pcj("dead", {
            **pc_doc, "verdict": {**pc_doc["verdict"], "n1_hit_rate": 0.0, "coco_hit_rate": 0.0}}))), "not competent: COCO")
        c["always_on_model_refused"] = _raises(lambda: _ok(_v3(_pcj("allon", {
            **pc_doc, "verdict": {**pc_doc["verdict"], "n1_hit_rate": 1.0, "coco_hit_rate": 1.0},
            "summary": {"clean_fp_outside_per_frame": 1.0, "clean_frac_frames_with_fp": 1.0}}))), "not competent: clean FP")
        c["same_ckpt_refused"] = _raises(lambda: _ok(_v3(_pcj("same", {**pc_doc, "ckpt_sha256": ev_sha}))))
        c["planted_ckpt_sha_mismatch_refused"] = _raises(lambda: _ok(_v3(_pcj("badck", {**pc_doc,
                                                                                         "ckpt_sha256": "f" * 64}))))
        bad_sha = dict(good["gate_positive_control"], json_sha256="0" * 64)
        c["json_sha_mismatch_refused"] = _raises(lambda: _ok(_v3({"gate_positive_control": bad_sha})))
        c["n3_control_for_n1_spec_refused"] = _raises(lambda: _ok(_v3({"gate_positive_control": dict(
            good["gate_positive_control"], control="n3")})))
        c["script_mismatch_refused"] = _raises(lambda: _ok(_v3(_pcj("scr", {**pc_doc, "script_sha256": "t" * 64}))))
        c["threshold_mismatch_refused"] = _raises(lambda: _ok(_v3(_pcj("thr", {
            **pc_doc, "verdict": {**pc_doc["verdict"], "abs_limit": 0.5}}))))
        c["valset_mismatch_refused"] = _raises(lambda: _ok(_v3(_pcj("vs", {**pc_doc,
                                                                           "set_digests": {"coco": "Z",
                                                                                           "clean": "K",
                                                                                           "n1_base": "B"}}))))
        c["seed_mismatch_refused"] = _raises(lambda: _ok(_v3(_pcj("seed", {**pc_doc, "cfg": {**pc_doc["cfg"],
                                                                                              "val_seed": 9}}))))
        c["offline_pc_refused"] = _raises(lambda: _ok(_v3(_pcj("off", {**pc_doc, "forge_mode": "disabled"}))))
        c["dirty_worker_pc_refused"] = _raises(lambda: _ok(_v3(_pcj("dirty", {**pc_doc,
                                                                              "worker_git_clean": False}))))
        c["dirty_gate_refused"] = _raises(lambda: _ok(_v3(good), {**gate_doc, "worker_git_clean": False}))
        sd_box["sd"] = {"train_cfg": {"planted_shortcut": {"spec": "unknown"}}, "worker_git_sha": "a" * 40}
        c["unknown_spec_refused"] = _raises(lambda: _ok(_v3(good)))
        sd_box["sd"] = {"train_cfg": {"x": 1}, "worker_git_sha": "a" * 40}
        c["no_planted_cfg_refused"] = _raises(lambda: _ok(_v3(good)))
        sd_box["sd"] = dict(good_sd, worker_git_sha="c" * 40)
        c["spec_not_committed_before_training_refused"] = _raises(lambda: _ok(_v3(good)), "spec must precede")
        # audit #79 corr. 3: planted training clean + online; cue bound to the N1 pass; gate cue-free; n1_base parity
        sd_box["sd"] = dict(good_sd, forge_mode="offline")
        c["planted_training_offline_refused"] = _raises(lambda: _ok(_v3(good)), "planted training checkpoint")
        sd_box["sd"] = dict(good_sd, worker_git_clean=False)
        c["planted_training_dirty_refused"] = _raises(lambda: _ok(_v3(good)), "planted training checkpoint")
        sd_box["sd"] = good_sd
        c["pc_without_injected_cue_refused"] = (
            _raises(lambda: _ok(_v3(_pcj("nocue", {k: v for k, v in pc_doc.items() if k != "planted_cue"}))),
                    "injected")
            and _raises(lambda: _ok(_v3(_pcj("cue0", {**pc_doc, "planted_cue": {**pc_doc["planted_cue"],
                                                                                 "n_injected": 0}}))), "injected")
            and _raises(lambda: _ok(_v3(_pcj("cuespec", {**pc_doc, "planted_cue": {**pc_doc["planted_cue"],
                                                                                    "spec": "h1_input_ring2px_v1"}}))),
                        "injected"))
        c["gate_with_injected_cue_refused"] = _raises(lambda: _ok(_v3(good), {
            **gate_doc, "planted_cue": {"injected": True, "n_injected": 3}}), "gate null control injected")
        c["n1_base_digest_mismatch_refused"] = _raises(lambda: _ok(_v3(_pcj("n1b", {
            **pc_doc, "set_digests": {**pc_doc["set_digests"], "n1_base": "Q"}}))), "n1_base")
        cur_src = (WS / MODULE_REL).read_text(encoding="utf-8")
        edited = cur_src.replace('"train_cue_frac": 0.5,', '"train_cue_frac": 0.25,', 1)
        c["ast_spec_parse_current_equal"] = specs_from_source(cur_src) == PLANTED_SHORTCUT_SPECS
        c["ast_spec_edited_after_training_detected"] = (
            specs_from_source(edited) is not None and specs_from_source(edited) != PLANTED_SHORTCUT_SPECS
            and specs_from_source("x = 1") is None and specs_from_source("def (") is None)
        c["default_commit_has_spec_rejects_garbage"] = not _default_commit_has_spec("z" * 40, "ring2px_const_v1")
        # real git history: 84a5136 (iter #79) committed h1_input_ring2px_v1; 700c82a (iter #78) had no module
        _rev = lambda r: subprocess.run(["git", "-C", str(WS), "rev-parse", r], capture_output=True, text=True,
                                        check=False).stdout.strip()
        c["real_git_spec_commit_check"] = (_default_commit_has_spec(_rev("84a5136"), "h1_input_ring2px_v1")
                                           and not _default_commit_has_spec(_rev("700c82a"), "h1_input_ring2px_v1")
                                           and not _default_commit_has_spec(_rev("84a5136"), "not_a_spec"))
        # audit #79 corr. 1: single entry point (mode online, clean tree, queue job, registry at HEAD, O_EXCL claim)
        qroot = tdp / "queue"
        (qroot / "running").mkdir(parents=True)
        job = "P1-20261226T000000Z-claude-V2-27-h1-ra60-v3"
        (qroot / "running" / f"{job}.yaml").write_text("cmd: [x]\n", encoding="utf-8")
        head = "d" * 40
        env_ok = {"ROADOBS_JOB_ID": job, "ROADOBS_GIT_SHA": head, "ROADOBS_GIT_DIRTY": "0"}
        cfg3 = "c" * 64
        reg3 = json.dumps({"versions": old + [{"version": 3, "ckpt_sha256": ev_sha, "config_sha256": cfg3,
                                               **good}]}).encode("utf-8")

        def _ob(mode: str = "online", *, env: dict[str, str] = env_ok, gs: tuple[str, bool] = (head, True),
                reg: bytes = reg3, split: str = "RA-classic-60", cfg: str = cfg3, croot: Path = tdp / "claims",
                laf: Callable[[], dict[str, Any]] | None = None) -> dict[str, Any]:
            return _open_budgeted(split, ev_sha, cfg, gate_doc, mode, env=env, git_state=gs,
                                  registry_bytes=lambda: reg, laf_check=laf, queue_root=qroot, claims_root=croot,
                                  pinned=PINNED_CONSUMED_ENTRY_SHA256, pc_kw=kw)

        c["entry_disabled_offline_refused"] = (_raises(lambda: _ob("disabled"), "online")
                                               and _raises(lambda: _ob("offline"), "online"))
        c["entry_dirty_tree_refused"] = _raises(lambda: _ob(gs=(head, False)), "clean git tree")
        c["entry_not_a_queue_job_refused"] = (
            _raises(lambda: _ob(env={}), "gpu_queue_runner job")
            and _raises(lambda: _ob(env={**env_ok, "ROADOBS_GIT_SHA": "e" * 40}), "gpu_queue_runner job")
            and _raises(lambda: _ob(env={**env_ok, "ROADOBS_GIT_DIRTY": "1"}), "gpu_queue_runner job")
            and _raises(lambda: _ob(env={**env_ok, "ROADOBS_JOB_ID": job + "-other"}), "gpu_queue_runner job"))
        c["entry_unregistered_refused_without_claim"] = (
            _raises(lambda: _ob(cfg="f" * 64), "not pre-registered") and not (tdp / "claims").exists())
        first = _ob()
        cp = Path(first["claim"]["path"])
        c["entry_valid_claim_written"] = (first["version_index"] == 3 and cp.is_file()
                                          and json.loads(cp.read_text())["job_id"] == job
                                          and first["registry_source"].startswith("HEAD:"))
        c["entry_second_claim_refused"] = _raises(lambda: _ob(), "already claimed")
        _laf_ok = lambda: {"registered": True, "config_sha256": cfg3}   # noqa: E731
        c["entry_laf_without_ra60_pass_refused"] = (
            _raises(lambda: _ob(split="LaF-train-G2-stride5-229", laf=_laf_ok), "kill_gate PASS")
            and _raises(lambda: _ob(split="LaF-train-G2-stride5-229", laf=_laf_ok, reg=json.dumps({"versions": old + [
                {"version": 3, "ckpt_sha256": ev_sha, "config_sha256": cfg3, **good, "status": "consumed",
                 "kill_gate": "FAIL", "result_forge_run": "res00003"}]}).encode("utf-8")), "kill_gate PASS"))
        reg3_pass = json.dumps({"versions": old + [{"version": 3, "ckpt_sha256": ev_sha, "config_sha256": cfg3, **good,
                                                    "status": "consumed", "kill_gate": "PASS",
                                                    "result_forge_run": "res00003"}]}).encode("utf-8")
        c["entry_laf_without_ra60_claim_refused"] = _raises(lambda: _ob(
            split="LaF-train-G2-stride5-229", laf=_laf_ok, reg=reg3_pass, croot=tdp / "claims_empty"), "claim")
        lafd = _ob(split="LaF-train-G2-stride5-229", laf=_laf_ok, reg=reg3_pass)
        c["entry_laf_claim_written"] = (Path(lafd["claim"]["path"]).is_file() and lafd["ra60_version"] == 3
                                        and _raises(lambda: _ob(split="LaF-train-G2-stride5-229", laf=None,
                                                                cfg="a" * 64), "governance")
                                        and _raises(lambda: _ob(split="LaF-train-G2-stride5-229", laf=_laf_ok,
                                                                reg=reg3_pass), "already claimed"))
        c["entry_public_rejects_caller_registry_pins_hooks"] = all(
            _raises(lambda k=k: open_budgeted_scoring("RA-classic-60", ckpt_sha=ev_sha, cfg_sha=cfg3, mode="online",
                                                      gate_doc=gate_doc, **{k: object()}), "caller-supplied")
            for k in ("versions_path", "registry_path", "pinned", "ckpt_loader", "commit_has_spec", "claims_root"))
        c["entry_public_disabled_offline_refused"] = all(
            _raises(lambda m=m: open_budgeted_scoring("RA-classic-60", ckpt_sha=ev_sha, cfg_sha=cfg3, mode=m,
                                                      gate_doc=gate_doc), "online") for m in ("disabled", "offline"))
        c["entry_public_unbudgeted_refused"] = _raises(lambda: open_budgeted_scoring(
            "DEV-synth-v1", ckpt_sha=ev_sha, cfg_sha=cfg3, mode="online"), "not a budgeted split")
        # corr. 5: dirty guard
        c["dirty_real_registry_refused"] = _raises(lambda: guard_budgeted_dirty(
            "RA-classic-60", allow_dirty=True, mode="disabled", registry_path=RA60_VERSIONS_FILE))
        c["dirty_online_refused"] = _raises(lambda: guard_budgeted_dirty(
            "RA-classic-60", allow_dirty=True, mode="online", registry_path=tdp / "reg.json"))
        guard_budgeted_dirty("RA-classic-60", allow_dirty=True, mode="disabled", registry_path=tdp / "reg.json")
        guard_budgeted_dirty("DEV-synth-484", allow_dirty=True, mode="online", registry_path=RA60_VERSIONS_FILE)
        c["dirty_selftest_and_unbudgeted_ok"] = True
        c["trained_method_refused_on_budgeted"] = (
            _raises(lambda: assert_frozen_baseline_on_budgeted("RA-classic-60", "e12_pixel_gating"), "corr. 5")
            and _raises(lambda: assert_frozen_baseline_on_budgeted("LaF-train-G2-stride5-229", "e24_meta"), "corr. 5"))
        assert_frozen_baseline_on_budgeted("RA-classic-60", "e05_fisher")
        assert_frozen_baseline_on_budgeted("DEV-synth-v1", "e12_pixel_gating")
        # shortcut rule parity with v2_tiny_rgb_null_control.shortcut_verdict
        c["rule_parity"] = (not shortcut_from_numbers(0.10, 0.40) and shortcut_from_numbers(0.101, 0.95)
                            and shortcut_from_numbers(0.08, 0.30) and shortcut_from_numbers(0.0, 0.0)
                            and not shortcut_from_numbers(0.05, 0.90))
    n_ok = sum(bool(v) for v in c.values())
    for k, v in c.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"ra60_budget self-test: {n_ok}/{len(c)} PASS")
    return 0 if n_ok == len(c) else 1


if __name__ == "__main__":
    sys.exit(self_test())
