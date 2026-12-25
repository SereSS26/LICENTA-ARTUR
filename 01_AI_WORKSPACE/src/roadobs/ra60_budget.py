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
* ``open_budgeted_scoring`` + ``claim_budgeted_slot`` (audit #79 corr. 1, audit #80 P2-1 / P2-2) — the **only**
  entry point for a trained model on RA-60 / LaF-229. Phase 1 (before the model is loaded): Forge online, clean
  tree, current queue job, registry at HEAD with the pins of this module, caller-supplied registry / pins / hooks
  refused, every unpinned ``consumed`` entry bound to its slot claim's Forge run. Phase 2 (inside the live online
  ``ForgeRun``, right before the first label): ``O_EXCL`` claim **per slot** (RA-60 ``slot_v{idx}.json``; pins +
  claims capped at 3; no Forge run already tagged with the slot), carrying ``forge_run_id`` and logged into the run;
  one ``.void.json`` (failure before the first label) allows a single retry. On LaF-229 the same checkpoint must
  hold a consumed RA-60 version with ``kill_gate == "PASS"`` whose ``result_forge_run`` is its claim's run and is
  ``kill_gate_vs_e05_pass == 1`` in Forge (P3-6).

Self-test: ``python -m roadobs.ra60_budget`` (CPU, no torch, no data reads); ``--forge-upload-test`` = the claim
logging on the full online upload path (temp roots, self-test slot tag), read back through the Forge API.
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
PC_PARITY_SET_KEYS = ("coco", "n1", "clean", "n1_base")   # n1_base: audit #79 corr. 3; n1: audit #80 corr. 4
# audit #80 corr. 4 (AMD-V2-S2-H1-01-ADD3 (b)): H1 set_digests = coco (TRAIN-VAL set_sha256), n1 (N1-VAL set_sha256),
# n1_base (N1-VAL n1_base_set_sha256) and clean (= n1_base: the clean pass of H1 is the N1 base frames)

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
    # audit #80 corr. 4: the gate must record explicitly that it injected nothing (a missing record is refused)
    if not isinstance(gcue, dict) or gcue.get("injected") is not False or gcue.get("n_injected") != 0 \
            or isinstance(gcue.get("n_injected"), bool):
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
CLAIMS_ROOT = QUEUE_ROOT / "budget_claims"        # git-ignored, next to the queue; O_EXCL files, never deleted
CLAIM_SCHEMA = "roadobs.budget_claim/v2"          # audit #80 P2-1/P2-2: per slot, bound to the live Forge run
VOID_SCHEMA = "roadobs.budget_void/v1"
_JOB_ID_RE = re.compile(r"^P[012]-\d{8}T\d{6}Z-[a-z0-9]+-[A-Za-z0-9._-]+$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SLOT_FILE_RE = re.compile(r"^slot_v(\d+)\.json$")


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


def slot_key(split: str, ckpt_sha: str, cfg_sha: str, version_index: int | None) -> str:
    """RA-60: one key per registry slot (``slot_v{idx}``, audit #80 P2-1); LaF-229: one key per (ckpt, cfg)."""
    if split == "RA-classic-60":
        if not isinstance(version_index, int) or not 1 <= version_index <= RA60_MAX_VERSIONS:
            raise ValueError(f"RA-60 slot index {version_index!r} outside 1..{RA60_MAX_VERSIONS}")
        return f"slot_v{version_index}"
    return f"{ckpt_sha}_{cfg_sha}"


def slot_tag(split: str, key: str) -> str:
    """Forge tag of every run that claimed the slot (independent trace of the git-ignored claim files)."""
    return f"ra60-slot:{key.removeprefix('slot_')}" if split == "RA-classic-60" else f"laf-claim:{key[:12]}_{key[65:77]}"


def _read_json(p: Path) -> dict[str, Any]:
    return json.loads(_read_once(p, p.name).decode("utf-8"))


def effective_claim(cdir: Path, key: str) -> dict[str, Any] | None:
    """The claim that holds the slot: the retry claim if the first one was voided, else the first one (or None)."""
    base, void, retry = cdir / f"{key}.json", cdir / f"{key}.void.json", cdir / f"{key}.retry.json"
    if retry.is_file():
        return _read_json(retry)
    if base.is_file():
        return _read_json(base)
    return None


def _check_consumed_bound_to_claims(doc: dict[str, Any], pinned: dict[int, str], claims_root: Path) -> None:
    """Audit #80 P2-2: an unpinned ``consumed`` / result-bearing entry needs its slot claim, with
    ``result_forge_run == claim.forge_run_id`` and the same (ckpt, cfg); a hand-edited ``consumed`` is refused."""
    for idx, e in enumerate(doc["versions"], start=1):
        if idx in pinned or not (e.get("status") == "consumed" or e.get("result_forge_run")):
            continue
        cl = effective_claim(claims_root / "RA-classic-60", f"slot_v{idx}")
        if (cl is None or cl.get("forge_run_id") != e.get("result_forge_run")
                or cl.get("ckpt_sha256") != e.get("ckpt_sha256") or cl.get("config_sha256") != e.get("config_sha256")
                or not _FORGE_ID_RE.fullmatch(str(e.get("result_forge_run") or ""))):
            raise ValueError(f"audit #80 P2-2: RA-60 v{idx} is marked consumed but result_forge_run "
                             f"{e.get('result_forge_run')!r} != its slot claim's forge_run_id; registry REFUSED")


def _precheck_env(split: str, mode: str, env: dict[str, str], git_state: tuple[str, bool],
                  queue_root: Path) -> tuple[str, str]:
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
    return head, job


def _open_budgeted(split: str, ckpt_sha: str, cfg_sha: str, gate_doc: dict[str, Any] | None, mode: str, *,
                   env: dict[str, str], git_state: tuple[str, bool], registry_bytes: Callable[[], bytes],
                   laf_check: Callable[[], dict[str, Any]] | None, queue_root: Path, claims_root: Path,
                   pinned: dict[int, str], pc_kw: dict[str, Any],
                   forge_run_lookup: Callable[[str], dict[str, Any]] | None = None) -> dict[str, Any]:
    """Phase 1 (precheck, no claim, no label): every check that does not need the live Forge run."""
    head, job = _precheck_env(split, mode, env, git_state, queue_root)
    if not (_HEX64_RE.fullmatch(str(ckpt_sha)) and _HEX64_RE.fullmatch(str(cfg_sha))):
        raise ValueError("open_budgeted_scoring: ckpt_sha / cfg_sha must be full SHA-256 hex digests")
    reg = registry_bytes()
    doc, reg_sha = _parse_registry(reg, pinned=pinned)
    _check_consumed_bound_to_claims(doc, pinned, claims_root)
    if split == "RA-classic-60":
        info = _match_registry_entry(doc, reg_sha, ckpt_sha, cfg_sha, gate_doc, f"HEAD:{RA60_VERSIONS_REL}",
                                     pinned=pinned, **pc_kw)
        info = {**info, "registry_source": f"HEAD:{RA60_VERSIONS_REL}"}
    else:
        if laf_check is None:
            raise ValueError("open_budgeted_scoring: LaF needs the governance CONFIRM registration check")
        # audit #79 P3-6 + audit #80 P2-2: the LaF slot of a trained model needs a consumed RA-60 version of the same
        # ckpt with kill_gate PASS whose result run == its slot claim's run, and Forge must show that run finished,
        # non-negative, kill_gate_vs_e05_pass == 1 and the same claim SHA in its config
        passed = [(i, e) for i, e in enumerate(doc["versions"], start=1)
                  if e.get("ckpt_sha256") == ckpt_sha and e.get("status") == "consumed"
                  and e.get("kill_gate") == "PASS" and _FORGE_ID_RE.fullmatch(str(e.get("result_forge_run") or ""))]
        if not passed:
            raise ValueError(f"audit #79 P3-6: LaF slot refused: ckpt {ckpt_sha[:12]} has no consumed RA-60 version "
                             f"with kill_gate PASS in HEAD:{RA60_VERSIONS_REL}; REFUSED")
        vidx, ventry = passed[0]
        rclaim = effective_claim(claims_root / "RA-classic-60", f"slot_v{vidx}")
        if rclaim is None or rclaim.get("forge_run_id") != ventry.get("result_forge_run"):
            raise ValueError(f"audit #80 P2-2: LaF slot refused: RA-60 slot_v{vidx} claim missing or its forge_run_id "
                             f"!= result_forge_run {ventry.get('result_forge_run')!r}; REFUSED")
        fr = (forge_run_lookup or _real_forge_run_lookup)(str(ventry["result_forge_run"]))
        fsum, fcfg = fr.get("summary") or {}, fr.get("config") or {}
        if (fr.get("state") != "finished" or "negative" in (fr.get("tags") or [])
                or float(fsum.get("kill_gate_vs_e05_pass", float("nan"))) != 1.0
                or (fcfg.get("budget_claim") or {}).get("claim_sha256") != rclaim.get("claim_sha256")):
            raise ValueError(f"audit #80 P2-2: LaF slot refused: Forge run {ventry['result_forge_run']} is not a "
                             "finished non-negative kill_gate_vs_e05_pass == 1 run of that RA-60 claim; REFUSED")
        info = {"governance": laf_check(), "ra60_version": vidx, "registry_sha256": reg_sha,
                "ra60_claim_sha256": rclaim.get("claim_sha256"), "ra60_result_forge_run": ventry["result_forge_run"]}
    key = slot_key(split, ckpt_sha, cfg_sha, info.get("version_index"))
    return {**info, "claim": None,
            "ticket": {"split": split, "ckpt_sha256": ckpt_sha, "config_sha256": cfg_sha, "git_sha": head,
                       "job_id": job, "registry_sha256": sha256_bytes(reg), "slot_key": key,
                       "slot_tag": slot_tag(split, key), "version_index": info.get("version_index")}}


def _claim_slot(ticket: dict[str, Any], *, run_id: str | None, run_mode: str | None,
                log_claim: Callable[[dict[str, Any]], None], env: dict[str, str], git_state: tuple[str, bool],
                registry_bytes: Callable[[], bytes], queue_root: Path, claims_root: Path, pinned: dict[int, str],
                prior_slot_runs: Callable[[str], list[dict[str, Any]]]) -> "BudgetClaim":
    """Phase 2 (audit #80 P2-1 + P2-2): inside the live online Forge run, right before the first label.

    Re-checks the precheck state (HEAD, clean tree, queue job, registry bytes at HEAD), refuses if the slot is held
    (RA-60: pinned slots + claimed slots reach the cap; a slot claimed once is never re-claimed, except one retry
    after a ``.void.json``), refuses if Forge already has another run tagged with this slot, then writes the
    ``O_EXCL`` claim with ``forge_run_id`` and logs it into the run (tag + config + summary)."""
    split = ticket["split"]
    if run_mode != "online" or not _FORGE_ID_RE.fullmatch(str(run_id or "")):
        raise ValueError(f"audit #80 P2-2: the claim needs the live ONLINE Forge run (mode={run_mode!r}, "
                         f"run_id={run_id!r}); REFUSED")
    head, job = _precheck_env(split, "online", env, git_state, queue_root)
    reg = registry_bytes()
    if head != ticket["git_sha"] or job != ticket["job_id"] or sha256_bytes(reg) != ticket["registry_sha256"]:
        raise ValueError("audit #80 P2-2: HEAD / queue job / registry changed between precheck and claim; REFUSED")
    doc, _ = _parse_registry(reg, pinned=pinned)
    _check_consumed_bound_to_claims(doc, pinned, claims_root)
    key = ticket["slot_key"]
    cdir = claims_root / split
    cdir.mkdir(parents=True, exist_ok=True)
    base, void, retry = cdir / f"{key}.json", cdir / f"{key}.void.json", cdir / f"{key}.retry.json"
    attempt, allowed_prior = 1, {str(run_id)}
    if base.exists():
        b = _read_json(base)
        if not void.is_file() or retry.exists():
            raise ValueError(f"audit #80 P2-1: ({split}, {key[:16]}) already claimed by run "
                             f"{b.get('forge_run_id')!r} ({base}); one score per slot; REFUSED")
        v = _read_json(void)
        if v.get("forge_run_id") != b.get("forge_run_id") or v.get("labels_started") is not False:
            raise ValueError(f"audit #80 P2-2: void of {key[:16]} does not match its claim (or labels were read); "
                             "retry REFUSED")
        attempt, allowed_prior = 2, {str(run_id), str(b.get("forge_run_id"))}
    elif split == "RA-classic-60":
        claimed = {int(m.group(1)) for f in cdir.iterdir() if (m := _SLOT_FILE_RE.match(f.name))}
        used = set(pinned) | claimed
        if ticket["version_index"] in used or len(used) >= RA60_MAX_VERSIONS:
            raise ValueError(f"audit #80 P2-1: RA-60 slots used {sorted(used)} (pins + claims) reach the cap "
                             f"{RA60_MAX_VERSIONS} or hold v{ticket['version_index']}; REFUSED")
    prior = prior_slot_runs(ticket["slot_tag"])
    stray = [r for r in prior if str(r.get("id")) not in allowed_prior
             or (attempt == 2 and str(r.get("id")) != str(run_id) and "negative" not in (r.get("tags") or []))]
    if stray:
        raise ValueError(f"audit #80 P2-1: Forge already holds run(s) {[r.get('id') for r in stray]} tagged "
                         f"{ticket['slot_tag']!r} (a voided run must be tagged negative); REFUSED")
    rec = {"schema": CLAIM_SCHEMA, "split": split, "slot_key": key, "slot_tag": ticket["slot_tag"],
           "attempt": attempt, "ckpt_sha256": ticket["ckpt_sha256"], "config_sha256": ticket["config_sha256"],
           "version_index": ticket["version_index"], "registry_sha256": ticket["registry_sha256"], "job_id": job,
           "git_sha": head, "forge_mode": run_mode, "forge_run_id": str(run_id), "pid": os.getpid(),
           "claimed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["claim_sha256"] = canonical_entry_sha256(rec)
    path = base if attempt == 1 else retry
    _write_excl(path, rec, f"audit #80 P2-1: ({split}, {key[:16]}) claim {path.name} exists; REFUSED")
    claim = BudgetClaim(rec, path, void if attempt == 1 else None)
    with claim:      # a log failure is before the first label: BudgetClaim.__exit__ writes the single void
        log_claim(rec)
    return claim


def _write_excl(path: Path, rec: dict[str, Any], msg: str) -> bytes:
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError:
        raise ValueError(msg) from None
    data = json.dumps(rec, sort_keys=True, indent=2).encode("utf-8")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return data


class BudgetClaim:
    """Holds a written claim. Use as a context manager around the scoring loop and read labels ONLY through
    ``label_loader(fn)``: an exception before the first label writes the single ``<slot>.void.json`` (``O_EXCL``,
    attempt 1 only) so one retry is possible; after the first label the slot is consumed whatever happens."""

    def __init__(self, rec: dict[str, Any], path: Path, void_path: Path | None) -> None:
        self.rec, self.path, self.void_path = rec, path, void_path
        self.labels_started = False
        self.void_written = False

    def label_loader(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        def _wrapped(*a: Any, **k: Any) -> Any:
            self.labels_started = True
            return fn(*a, **k)
        return _wrapped

    def __enter__(self) -> "BudgetClaim":
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        if exc is not None and not self.labels_started and self.void_path is not None:
            try:
                _write_excl(self.void_path, {"schema": VOID_SCHEMA, "slot_key": self.rec["slot_key"],
                                             "forge_run_id": self.rec["forge_run_id"], "labels_started": False,
                                             "claim_sha256": self.rec["claim_sha256"],
                                             "reason": f"{type(exc).__name__}: {str(exc)[:300]}",
                                             "voided_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                            "void exists")
                self.void_written = True
            except ValueError:
                pass
        return False


def _forge_api() -> Any:
    import wandb

    return wandb.Api(timeout=60)


def _forge_path() -> str:
    from roadobs.tracking import DEFAULT_ENTITY, DEFAULT_PROJECT

    return f"{os.environ.get('ROADOBS_WANDB_ENTITY', DEFAULT_ENTITY)}/{os.environ.get('ROADOBS_WANDB_PROJECT', DEFAULT_PROJECT)}"


def _real_prior_slot_runs(tag: str) -> list[dict[str, Any]]:
    """Every Forge run that claimed ``tag`` (secondary trace; the primary guard is the ``O_EXCL`` claim file).

    In the iter #81 upload test (``wm71beig``) the Forge search returned the shared ``budget-claim`` tag ~1 min after
    the run and the per-slot tag (and the summary) only several minutes later (index / summary lag, not a refusal).
    The server query therefore uses ``budget-claim`` and the slot is matched client-side (tag or
    ``config.budget_claim.slot_tag``); a run claimed minutes earlier may still be invisible here."""
    out = []
    for r in _forge_api().runs(_forge_path(), filters={"tags": {"$in": ["budget-claim"]}}):
        tags = list(r.tags or [])
        bc = dict(r.config).get("budget_claim") or {}
        if tag in tags or (isinstance(bc, dict) and bc.get("slot_tag") == tag):
            out.append({"id": r.id, "tags": tags, "state": r.state})
    return out


def _real_forge_run_lookup(run_id: str) -> dict[str, Any]:
    r = _forge_api().run(f"{_forge_path()}/{run_id}")
    return {"id": r.id, "tags": list(r.tags or []), "state": r.state, "summary": dict(r.summary),
            "config": dict(r.config)}


def _real_log_claim(frun: Any) -> Callable[[dict[str, Any]], None]:
    def _log(rec: dict[str, Any]) -> None:
        run = frun.run
        run.tags = tuple(dict.fromkeys([*(run.tags or ()), rec["slot_tag"], "budget-claim"]))
        run.config.update({"budget_claim": dict(rec)}, allow_val_change=True)
        run.summary.update({"budget_claim_sha256": rec["claim_sha256"], "budget_claim_attempt": rec["attempt"]})
    return _log


def open_budgeted_scoring(split: str, *, ckpt_sha: str, cfg_sha: str, mode: str,
                          gate_doc: dict[str, Any] | None = None, laf_config: dict[str, Any] | None = None,
                          laf_manifest: str | Path | None = None, **caller_supplied: Any) -> dict[str, Any]:
    """Audit #79 corr. 1 / #80: phase 1 of the ONLY way a trained model scores RA-classic-60 / LaF-229.

    Requires Forge ``online``, a clean tree, the current ``gpu_queue_runner`` job (``ROADOBS_JOB_ID`` + its
    ``queue/running/<job>.yaml``, queue sha == HEAD), the RA-60 registry **as committed at HEAD** with the pins of
    this module (LaF: ``governance.require_registered`` with the manifest, also at HEAD). Writes **no** claim: the
    claim is phase 2, ``claim_budgeted_slot(info, frun)``, inside the live Forge run, before the first label.
    Any caller-supplied registry / pin / hook is refused.
    """
    if caller_supplied:
        raise ValueError(f"audit #79 corr. 1: caller-supplied {sorted(caller_supplied)} refused (registry, pins and "
                         "hooks are fixed in roadobs.ra60_budget); REFUSED")
    if split not in BUDGETED_SPLITS:
        raise ValueError(f"open_budgeted_scoring: {split!r} is not a budgeted split")
    if split != "RA-classic-60" and (laf_config is None or laf_manifest is None):
        raise ValueError("audit #80 corr. 5: LaF-229 needs laf_config AND laf_manifest (manifest identity); REFUSED")

    def _laf() -> dict[str, Any]:
        from roadobs import governance

        rec = governance.require_registered(split, laf_config or {}, manifest_path=laf_manifest)
        if rec.get("config_sha256") != cfg_sha or rec.get("registered") is not True:
            raise ValueError("open_budgeted_scoring: LaF config hash != cfg_sha or not registered; REFUSED")
        return rec

    return _open_budgeted(split, ckpt_sha, cfg_sha, gate_doc, mode, env=dict(os.environ),
                          git_state=_real_git_state(), registry_bytes=_registry_bytes_at_head,
                          laf_check=_laf if split != "RA-classic-60" else None, queue_root=QUEUE_ROOT,
                          claims_root=CLAIMS_ROOT, pinned=PINNED_CONSUMED_ENTRY_SHA256, pc_kw={})


def claim_budgeted_slot(info: dict[str, Any], frun: Any) -> BudgetClaim:
    """Audit #80 P2-1 + P2-2: phase 2, called inside ``with ForgeRun(...) as frun`` after the model and the cache
    writer are loaded, immediately before the first label. ``frun`` must be a live ``roadobs.tracking.ForgeRun`` in
    mode ``online``; returns the ``BudgetClaim`` context (labels only via ``claim.label_loader``)."""
    from roadobs.tracking import ForgeRun

    if not isinstance(frun, ForgeRun):
        raise ValueError("audit #80 P2-2: claim_budgeted_slot needs the live roadobs.tracking.ForgeRun; REFUSED")
    run = frun.run
    run_mode = "online" if (frun.mode == "online" and not getattr(run, "offline", False)
                            and not getattr(run, "disabled", False)) else str(frun.mode)
    return _claim_slot(info["ticket"], run_id=frun.run_id, run_mode=run_mode, log_claim=_real_log_claim(frun),
                       env=dict(os.environ), git_state=_real_git_state(), registry_bytes=_registry_bytes_at_head,
                       queue_root=QUEUE_ROOT, claims_root=CLAIMS_ROOT, pinned=PINNED_CONSUMED_ENTRY_SHA256,
                       prior_slot_runs=_real_prior_slot_runs)


def private_call_sites(roots: tuple[str, ...] = ("scripts", "src", "eval"), base: Path = WS) -> list[str]:
    """Audit #80 corr. 5 (static guard): every ``ra60_budget._private`` use outside this module (attribute access on
    an alias of the module, or ``from roadobs.ra60_budget import _x``)."""
    import ast

    hits: list[str] = []
    for root in roots:
        for f in sorted((base / root).rglob("*.py")):
            if f.resolve() == Path(__file__).resolve():
                continue
            try:
                tree = ast.parse(f.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError):
                continue
            aliases: set[str] = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom) and n.module in ("roadobs.ra60_budget", "ra60_budget"):
                    hits += [f"{f.relative_to(base)}:{n.lineno} import {a.name}" for a in n.names
                             if a.name.startswith("_")]
                if isinstance(n, ast.ImportFrom) and n.module == "roadobs":
                    aliases |= {a.asname or a.name for a in n.names if a.name == "ra60_budget"}
                if isinstance(n, ast.Import):
                    aliases |= {a.asname or a.name for a in n.names if a.name.endswith("ra60_budget")}
            for n in ast.walk(tree):
                if (isinstance(n, ast.Attribute) and n.attr.startswith("_") and not n.attr.startswith("__")
                        and isinstance(n.value, ast.Name) and n.value.id in aliases):
                    hits.append(f"{f.relative_to(base)}:{n.lineno} {n.value.id}.{n.attr}")
    return hits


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
                    "set_digests": {"coco": "C", "n1": "N", "clean": "K", "n1_base": "B"},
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
                                                                           "set_digests": {"coco": "Z", "n1": "N",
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
        c["n1_digest_mismatch_refused"] = _raises(lambda: _ok(_v3(_pcj("n1d", {
            **pc_doc, "set_digests": {**pc_doc["set_digests"], "n1": "Q"}}))), "set_digests.n1 ")
        c["gate_without_cue_record_refused"] = (
            _raises(lambda: _ok(_v3(good), {k: v for k, v in gate_doc.items() if k != "planted_cue"}),
                    "gate null control injected")
            and _raises(lambda: _ok(_v3(good), {**gate_doc, "planted_cue": {"injected": False}}),
                        "gate null control injected"))
        # audit #79 corr. 1 + audit #80 P2-1/P2-2: precheck (no claim) then per-slot claim inside the online run
        qroot = tdp / "queue"
        (qroot / "running").mkdir(parents=True)
        job = "P1-20261226T000000Z-claude-V2-27-h1-ra60-v3"
        (qroot / "running" / f"{job}.yaml").write_text("cmd: [x]\n", encoding="utf-8")
        head = "d" * 40
        env_ok = {"ROADOBS_JOB_ID": job, "ROADOBS_GIT_SHA": head, "ROADOBS_GIT_DIRTY": "0"}
        cfg3 = "c" * 64
        v3e = {"version": 3, "ckpt_sha256": ev_sha, "config_sha256": cfg3, **good}
        reg3 = json.dumps({"versions": old + [v3e]}).encode("utf-8")
        forge: dict[str, Any] = {"runs": [], "lookup": {}}
        logged: list[dict[str, Any]] = []

        def _ob(mode: str = "online", *, env: dict[str, str] = env_ok, gs: tuple[str, bool] = (head, True),
                reg: bytes = reg3, split: str = "RA-classic-60", cfg: str = cfg3, croot: Path = tdp / "claims",
                laf: Callable[[], dict[str, Any]] | None = None, ck: str = ev_sha) -> dict[str, Any]:
            return _open_budgeted(split, ck, cfg, gate_doc, mode, env=env, git_state=gs,
                                  registry_bytes=lambda: reg, laf_check=laf, queue_root=qroot, claims_root=croot,
                                  pinned=PINNED_CONSUMED_ENTRY_SHA256, pc_kw=kw,
                                  forge_run_lookup=lambda rid: forge["lookup"][rid])

        def _cl(info: dict[str, Any], run_id: str | None = "run00001", run_mode: str | None = "online", *,
                reg: bytes = reg3, croot: Path = tdp / "claims", gs: tuple[str, bool] = (head, True),
                log: Callable[[dict[str, Any]], None] | None = None) -> BudgetClaim:
            return _claim_slot(info["ticket"], run_id=run_id, run_mode=run_mode, log_claim=log or logged.append,
                               env=env_ok, git_state=gs, registry_bytes=lambda: reg, queue_root=qroot,
                               claims_root=croot, pinned=PINNED_CONSUMED_ENTRY_SHA256,
                               prior_slot_runs=lambda tag: [r for r in forge["runs"] if tag in r["tags"]])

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
        pre = _ob()
        c["precheck_writes_no_claim"] = (pre["claim"] is None and not (tdp / "claims").exists()
                                         and pre["ticket"]["slot_key"] == "slot_v3"
                                         and pre["ticket"]["slot_tag"] == "ra60-slot:v3")
        # P2-2: the claim needs the live online run (id + mode verified on the run, not declared by the caller)
        c["claim_needs_online_run"] = (_raises(lambda: _cl(pre, run_mode="disabled"), "ONLINE")
                                       and _raises(lambda: _cl(pre, run_mode="offline"), "ONLINE")
                                       and _raises(lambda: _cl(pre, run_id=None), "ONLINE")
                                       and _raises(lambda: _cl(pre, run_id="Bad-Id"), "ONLINE")
                                       and not (tdp / "claims" / "RA-classic-60" / "slot_v3.json").exists())
        c["claim_registry_or_head_changed_refused"] = (
            _raises(lambda: _cl(pre, reg=reg3 + b" "), "changed between precheck and claim")
            and _raises(lambda: _cl(pre, gs=("e" * 40, True)), "gpu_queue_runner job"))
        forge["runs"] = [{"id": "zzzz9999", "tags": ["ra60-slot:v3"]}]
        c["claim_forge_slot_run_exists_refused"] = (
            _raises(lambda: _cl(pre), "Forge already holds")
            and not (tdp / "claims" / "RA-classic-60" / "slot_v3.json").exists())
        forge["runs"] = [{"id": "run00001", "tags": ["ra60-slot:v3"]}]
        cl1 = _cl(pre)
        rec1 = json.loads(cl1.path.read_text())
        c["claim_written_with_forge_run_and_logged"] = (
            cl1.path.name == "slot_v3.json" and rec1["forge_run_id"] == "run00001" and rec1["attempt"] == 1
            and rec1["claim_sha256"] == canonical_entry_sha256({k: v for k, v in rec1.items() if k != "claim_sha256"})
            and logged and logged[-1]["claim_sha256"] == rec1["claim_sha256"])
        # P2-1: rewriting v3 after the claim into (B, cfgB) does not get a second score of slot v3
        ck_b, cfg_b = "b" * 64, "a" * 64
        reg3b = json.dumps({"versions": old + [dict(v3e, ckpt_sha256=ck_b, config_sha256=cfg_b)]}).encode("utf-8")
        c["rewrite_v3_after_claim_refused"] = _raises(
            lambda: _cl(_ob(reg=reg3b, ck=ck_b, cfg=cfg_b), run_id="run00002", reg=reg3b), "already claimed")
        c["second_claim_same_slot_refused"] = _raises(lambda: _cl(pre, run_id="run00003"), "already claimed")
        # pins + claimed slots reach the cap: a v4 can never be claimed (registry cap 3 + slot cap)
        c["slot_cap_pins_plus_claims"] = _raises(lambda: _claim_slot(
            {**pre["ticket"], "slot_key": "slot_v1", "version_index": 1}, run_id="run00004", run_mode="online",
            log_claim=logged.append, env=env_ok, git_state=(head, True), registry_bytes=lambda: reg3,
            queue_root=qroot, claims_root=tdp / "claims", pinned=PINNED_CONSUMED_ENTRY_SHA256,
            prior_slot_runs=lambda tag: []), "reach the cap")
        # P2-2: failure before the first label -> one void -> one retry; failure after the first label -> no void
        vroot = tdp / "claims_void"
        forge["runs"] = []
        try:
            with _cl(pre, croot=vroot, run_id="runvoid1"):
                raise RuntimeError("model load failed")
        except RuntimeError:
            pass
        vfile = vroot / "RA-classic-60" / "slot_v3.void.json"
        forge["runs"] = [{"id": "runvoid1", "tags": ["ra60-slot:v3"]}]
        c["retry_refused_if_voided_run_not_negative"] = _raises(
            lambda: _cl(pre, croot=vroot, run_id="runretry"), "Forge already holds")
        forge["runs"] = [{"id": "runvoid1", "tags": ["ra60-slot:v3", "negative"]}]
        cl2 = _cl(pre, croot=vroot, run_id="runretry")
        c["void_then_single_retry"] = (vfile.is_file() and cl2.path.name == "slot_v3.retry.json"
                                       and json.loads(cl2.path.read_text())["attempt"] == 2
                                       and effective_claim(vroot / "RA-classic-60", "slot_v3")["forge_run_id"]
                                       == "runretry")
        try:
            with cl2:
                raise RuntimeError("second failure before labels")
        except RuntimeError:
            pass
        c["second_void_impossible"] = (not cl2.void_written
                                       and _raises(lambda: _cl(pre, croot=vroot, run_id="run3rd00"), "already claimed"))
        lroot = tdp / "claims_lbl"
        forge["runs"] = []
        cl3 = _cl(pre, croot=lroot, run_id="runlbl01")
        try:
            with cl3:
                cl3.label_loader(lambda: 0)()
                raise RuntimeError("crash after the first label")
        except RuntimeError:
            pass
        c["no_void_after_first_label"] = (not cl3.void_written
                                          and not (lroot / "RA-classic-60" / "slot_v3.void.json").exists()
                                          and _raises(lambda: _cl(pre, croot=lroot, run_id="runlbl02"),
                                                      "already claimed"))
        lroot2 = tdp / "claims_logfail"

        def _boom(_r: dict[str, Any]) -> None:
            raise RuntimeError("forge log failed")
        c["log_failure_before_label_leaves_claim_and_void"] = (
            _raises(lambda: _cl(pre, croot=lroot2, run_id="runlog01", log=_boom))
            and (lroot2 / "RA-classic-60" / "slot_v3.json").is_file()
            and json.loads((lroot2 / "RA-classic-60" / "slot_v3.void.json").read_text())["forge_run_id"] == "runlog01")
        # P2-2: consumed requires result_forge_run == the slot claim's forge_run_id
        cons = lambda rid: json.dumps({"versions": old + [dict(v3e, status="consumed", kill_gate="PASS",  # noqa: E731
                                                               result_forge_run=rid)]}).encode("utf-8")
        _laf_ok = lambda: {"registered": True, "config_sha256": cfg3}   # noqa: E731
        c["consumed_without_matching_claim_refused"] = (
            _raises(lambda: _ob(split="LaF-train-G2-stride5-229", laf=_laf_ok, reg=cons("other001")),
                    "result_forge_run")
            and _raises(lambda: _ob(split="LaF-train-G2-stride5-229", laf=_laf_ok, reg=cons("run00001"),
                                    croot=tdp / "claims_empty"), "result_forge_run"))
        c["entry_laf_without_ra60_pass_refused"] = (
            _raises(lambda: _ob(split="LaF-train-G2-stride5-229", laf=_laf_ok), "kill_gate PASS")
            and _raises(lambda: _ob(split="LaF-train-G2-stride5-229", laf=_laf_ok, reg=json.dumps({"versions": old + [
                dict(v3e, status="consumed", kill_gate="FAIL", result_forge_run="run00001")]}).encode("utf-8")),
                "kill_gate PASS"))
        good_run = {"id": "run00001", "state": "finished", "tags": ["ra60-slot:v3"],
                    "summary": {"kill_gate_vs_e05_pass": 1.0},
                    "config": {"budget_claim": {"claim_sha256": rec1["claim_sha256"]}}}
        for name, bad in (("forge_negative", {"tags": ["negative"]}), ("forge_fail", {"summary": {}}),
                          ("forge_crashed", {"state": "crashed"}),
                          ("forge_other_claim", {"config": {"budget_claim": {"claim_sha256": "0" * 64}}})):
            forge["lookup"] = {"run00001": {**good_run, **bad}}
            c[f"entry_laf_{name}_refused"] = _raises(lambda: _ob(split="LaF-train-G2-stride5-229", laf=_laf_ok,
                                                                 reg=cons("run00001")), "Forge run")
        forge["lookup"] = {"run00001": good_run}
        lafd = _ob(split="LaF-train-G2-stride5-229", laf=_laf_ok, reg=cons("run00001"))
        c["entry_laf_precheck_ok"] = (lafd["ra60_version"] == 3 and lafd["ra60_result_forge_run"] == "run00001"
                                      and lafd["claim"] is None)
        forge["runs"] = []
        lcl = _cl(lafd, run_id="laf00001", reg=cons("run00001"))
        c["entry_laf_claim_written"] = (lcl.path.is_file() and lcl.path.parent.name == "LaF-train-G2-stride5-229"
                                        and _raises(lambda: _cl(lafd, run_id="laf00002", reg=cons("run00001")),
                                                    "already claimed"))
        c["entry_public_rejects_caller_registry_pins_hooks"] = all(
            _raises(lambda k=k: open_budgeted_scoring("RA-classic-60", ckpt_sha=ev_sha, cfg_sha=cfg3, mode="online",
                                                      gate_doc=gate_doc, **{k: object()}), "caller-supplied")
            for k in ("versions_path", "registry_path", "pinned", "ckpt_loader", "commit_has_spec", "claims_root",
                      "prior_slot_runs", "forge_run_lookup"))
        c["entry_public_disabled_offline_refused"] = all(
            _raises(lambda m=m: open_budgeted_scoring("RA-classic-60", ckpt_sha=ev_sha, cfg_sha=cfg3, mode=m,
                                                      gate_doc=gate_doc), "online") for m in ("disabled", "offline"))
        c["entry_public_unbudgeted_refused"] = _raises(lambda: open_budgeted_scoring(
            "DEV-synth-v1", ckpt_sha=ev_sha, cfg_sha=cfg3, mode="online"), "not a budgeted split")
        # audit #80 corr. 5: laf_manifest mandatory; claim needs a real ForgeRun; real registry at HEAD parses
        c["entry_laf_manifest_mandatory"] = (
            _raises(lambda: open_budgeted_scoring("LaF-train-G2-stride5-229", ckpt_sha=ev_sha, cfg_sha=cfg3,
                                                  mode="online", laf_config={"x": 1}), "laf_manifest")
            and _raises(lambda: open_budgeted_scoring("LaF-train-G2-stride5-229", ckpt_sha=ev_sha, cfg_sha=cfg3,
                                                      mode="online", laf_manifest="m.json"), "laf_manifest"))
        c["claim_public_needs_forgerun"] = _raises(lambda: claim_budgeted_slot(pre, object()), "ForgeRun")
        head_doc, head_sha = _parse_registry(_registry_bytes_at_head())
        c["real_registry_at_head_parses"] = ([e["version"] for e in head_doc["versions"]] == [1, 2]
                                             and len(head_sha) == 64
                                             and all(e.get("status") == "consumed" for e in head_doc["versions"]))
        c["static_guard_no_private_calls"] = not private_call_sites()
        (tdp / "g" / "scripts").mkdir(parents=True)
        (tdp / "g" / "scripts" / "bad.py").write_text(
            "from roadobs import ra60_budget as rb\nfrom roadobs.ra60_budget import _claim_slot\n"
            "import roadobs.ra60_budget as r2\nrb._open_budgeted(1)\nrb.open_budgeted_scoring\nr2._real_git_state()\n",
            encoding="utf-8")
        c["static_guard_detects_planted_private_calls"] = len(private_call_sites(("scripts",), tdp / "g")) == 3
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


def forge_upload_test() -> int:
    """Audit #80 P2-2: the claim logging on the FULL upload path (online Forge run, CPU, temp claims / queue roots,
    a self-test slot tag so no real slot is touched), then read back through the Forge API."""
    from roadobs.tracking import ForgeRun, collect_provenance

    head, clean = _real_git_state()
    with tempfile.TemporaryDirectory(dir="/var/tmp") as td:
        tdp = Path(td)
        job = "P1-20261226T000000Z-claude-ra60-budget-upload-test"
        (tdp / "queue" / "running").mkdir(parents=True)
        (tdp / "queue" / "running" / f"{job}.yaml").write_text("cmd: [x]\n", encoding="utf-8")
        env = {"ROADOBS_JOB_ID": job, "ROADOBS_GIT_SHA": head, "ROADOBS_GIT_DIRTY": "0"}
        reg = _registry_bytes_at_head()
        tag = f"ra60-slot-selftest:v3-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        ticket = {"split": "RA-classic-60", "ckpt_sha256": "e" * 64, "config_sha256": "c" * 64, "git_sha": head,
                  "job_id": job, "registry_sha256": sha256_bytes(reg), "slot_key": "slot_v3", "slot_tag": tag,
                  "version_index": 3}
        with ForgeRun(stage="smoke", task_id="ra60-budget-upload-test", agent="claude", split="none",
                      prereg_id="PREREG_V2", provenance=collect_provenance(), mode="online",
                      tags=("self-test", "budget-claim-upload-test"), run_dir=tdp / "wandb") as frun:
            claim = _claim_slot(ticket, run_id=frun.run_id, run_mode=frun.mode, log_claim=_real_log_claim(frun),
                                env=env, git_state=(head, clean), registry_bytes=lambda: reg,
                                queue_root=tdp / "queue", claims_root=tdp / "claims",
                                pinned=PINNED_CONSUMED_ENTRY_SHA256, prior_slot_runs=_real_prior_slot_runs)
            rid = frun.run_id
            frun.log({"budget_claim_upload_test/step": 1.0}, step=1)   # real evaluators log history too
            frun.finalize(n_evaluated=1, n_manifest=1, metrics={"budget_claim_upload_test": 1.0},
                          log_rich_charts=False)
        c: dict[str, bool] = {}
        back: dict[str, Any] = {}
        for _ in range(24):          # Forge API visibility lag (memory: config edits can take minutes)
            time.sleep(10)
            back = _real_forge_run_lookup(str(rid))
            if ((back.get("config") or {}).get("budget_claim") and tag in back.get("tags", [])
                    and (back.get("summary") or {}).get("budget_claim_sha256")):
                break
        bc = (back.get("config") or {}).get("budget_claim") or {}
        c["claim_in_forge_config"] = bc.get("claim_sha256") == claim.rec["claim_sha256"] and bc.get("forge_run_id") == rid
        c["slot_tag_on_run"] = tag in back.get("tags", []) and "budget-claim" in back.get("tags", [])
        c["summary_claim_sha"] = (back.get("summary") or {}).get("budget_claim_sha256") == claim.rec["claim_sha256"]
        c["prior_slot_query_finds_run"] = [r["id"] for r in _real_prior_slot_runs(tag)] == [rid]
        for k, v in c.items():
            print(f"  [{'PASS' if v else 'FAIL'}] {k}")
        print(f"ra60_budget forge upload test (run {rid}): {sum(c.values())}/{len(c)} PASS")
        return 0 if all(c.values()) else 1


if __name__ == "__main__":
    sys.exit(forge_upload_test() if "--forge-upload-test" in sys.argv[1:] else self_test())
