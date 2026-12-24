"""PREREG_V2 three-tier governance (EXPLORE / CONFIRM / FINAL) + prospective CONFIRM registry (audit #57 obs. 3).

* ``tier_of(split)``: PREREG_V2 §1 -> ``EXPLORE`` (TRAIN*, DEV-synth, RA-60 parity), ``CONFIRM`` (DEV-real LaF-229 /
  LaF-1030 and SELECT = SMIYC OT-val-30 / AT-val-10), ``FINAL`` (HOLDOUT / SOS: always refused here).
* ``require_registered(split, config)``: a CONFIRM evaluation may run only if ``sha256(canonical_json(config))`` is an
  entry of ``configs/method/v2_confirm_registry.json`` **as committed at HEAD** (file clean in the work tree), so the
  configuration hash provably predates the result. Budgets (PREREG_V2 §1/§3) are checked on every call: at most 9 new
  configurations consume the LaF-229 budget and at most 2 SELECT selection decisions exist.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Final

WS: Final[Path] = Path(__file__).resolve().parents[2]
REGISTRY_REL: Final[str] = "configs/method/v2_confirm_registry.json"
SCHEMA: Final[str] = "roadobs.v2_confirm_registry/v1"

LAF_229: Final[str] = "LaF-train-G2-stride5-229"
SELECT_SPLITS: Final[frozenset[str]] = frozenset({"SMIYC-OT-val-30", "SMIYC-AT-val-10"})
LAF_1030: Final[str] = "LaF-trainValid-1030"  # = manifests/laf_train_valid_1030.json "split" (audit #59: was misnamed)
DEV_REAL_SPLITS: Final[frozenset[str]] = frozenset({LAF_229, LAF_1030})
MAX_LAF_NEW_CONFIGS: Final[int] = 9
MAX_SELECT_DECISIONS: Final[int] = 2
FINAL_TOKENS: Final[tuple[str, ...]] = ("holdout", "sos", "noknown", "fishyscapes")  # raw lower-case substrings
# audit #60 corr. 2: HOLDOUT = LaF-NoKnown + FS-LaF val (PREREG_V2 §1). Every FS-LaF alias is FINAL. Matched on the
# separator-free form so "FS-LaF", "FS_LaF", "fs laf", "FSLaF", "FS-LostAndFound", "Fishyscapes-LaF" all collapse.
FINAL_COMPACT: Final[tuple[str, ...]] = ("holdout", "noknown", "fishyscape", "fslaf", "fslostandfound", "fsval",
                                         "fsstatic", "hold0ut")
FINAL_WORDS: Final[frozenset[str]] = frozenset({"fs", "sos"})  # whole tokens only (too short for substring match)


class GovernanceError(RuntimeError):
    pass


def is_final_text(text: str) -> bool:
    """True if a split name / path / tag names a FINAL (HOLDOUT / SOS) set under any spelling (default-deny)."""
    s = str(text).lower()
    if any(t in s for t in FINAL_TOKENS):
        return True
    words = [w for w in re.split(r"[^a-z0-9]+", s) if w]
    compact = "".join(words)
    return any(t in compact for t in FINAL_COMPACT) or any(w in FINAL_WORDS for w in words)


def tier_of(split: str) -> str:
    s = split.lower()
    if is_final_text(split):
        return "FINAL"
    if split in DEV_REAL_SPLITS or split in SELECT_SPLITS:
        return "CONFIRM"
    if "laf" in s or "smiyc" in s or "lostandfound" in s:  # default-deny: any other LaF / SMIYC split is CONFIRM
        return "CONFIRM"
    return "EXPLORE"


def tier_tags(split: str) -> tuple[str, ...]:
    t = tier_of(split)
    sub = "select" if split in SELECT_SPLITS else ("dev-real" if split in DEV_REAL_SPLITS else None)
    return (f"tier:{t}",) + ((f"confirm:{sub}",) if sub else ())


def config_sha256(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _git(*args: str, ws: Path = WS) -> str:
    r = subprocess.run(["git", "-C", str(ws), *args], capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise GovernanceError(f"git {' '.join(args)} failed: {r.stderr.strip()[:200]}")
    return r.stdout


def load_registry_at_head(ws: Path = WS) -> tuple[dict[str, Any], str]:
    """Registry content as committed at HEAD (+ the last commit that touched it). Refuses an uncommitted edit."""
    if _git("status", "--porcelain", "--", REGISTRY_REL, ws=ws).strip():
        raise GovernanceError(f"{REGISTRY_REL} has uncommitted changes: register configs in a commit first")
    reg = json.loads(_git("show", f"HEAD:./{REGISTRY_REL}", ws=ws))  # ./ = relative to ws (repo root may be a parent)
    if reg.get("schema") != SCHEMA:
        raise GovernanceError(f"registry schema {reg.get('schema')!r} != {SCHEMA}")
    commit = _git("log", "-n1", "--format=%H", "--", REGISTRY_REL, ws=ws).strip()
    return reg, commit


def check_budgets(reg: dict[str, Any]) -> dict[str, int]:
    ents = reg.get("entries", [])
    laf = sorted({e["prereg_slot"] for e in ents if e.get("split") == LAF_229 and e.get("consumes_laf_budget")})
    n_sel = sum(1 for d in reg.get("selection_decisions", []))
    if len(laf) > MAX_LAF_NEW_CONFIGS:
        raise GovernanceError(f"LaF-229 budget exceeded: {len(laf)} configs > {MAX_LAF_NEW_CONFIGS}")
    if n_sel > MAX_SELECT_DECISIONS:
        raise GovernanceError(f"SELECT budget exceeded: {n_sel} decisions > {MAX_SELECT_DECISIONS}")
    ids = [e["config_sha256"] for e in ents]
    for e in ents:
        if config_sha256(e["config"]) != e["config_sha256"]:
            raise GovernanceError(f"registry entry {e.get('id')} config_sha256 does not match its config")
    if len(set(zip(ids, (e["split"] for e in ents)))) != len(ents):
        raise GovernanceError("duplicate (config_sha256, split) registry entries")
    return {"laf229_slots_used": len(laf), "laf229_slots_max": MAX_LAF_NEW_CONFIGS,
            "select_decisions_used": n_sel, "select_decisions_max": MAX_SELECT_DECISIONS}


def require_registered(split: str, config: dict[str, Any], ws: Path = WS) -> dict[str, Any]:
    """EXPLORE -> no-op record; CONFIRM -> the committed registry must contain this exact (split, config hash)."""
    tier = tier_of(split)
    h = config_sha256(config)
    if tier == "FINAL":
        raise GovernanceError(f"{split}: FINAL tier (HOLDOUT/SOS) is sealed until V2_FINAL_FREEZE")
    if tier == "EXPLORE":
        return {"tier": tier, "config_sha256": h, "registered": False}
    reg, commit = load_registry_at_head(ws)
    budgets = check_budgets(reg)
    hits = [e for e in reg["entries"] if e["split"] == split and e["config_sha256"] == h]
    if not hits:
        raise GovernanceError(f"{split} is CONFIRM: config {h[:12]} is not registered in {REGISTRY_REL} at HEAD "
                              f"(register + commit it BEFORE running)")
    e = hits[0]
    if not e.get("prospective", False):
        raise GovernanceError(f"registry entry {e['id']} is retro-registered (prospective=false): cannot be re-run")
    return {"tier": tier, "config_sha256": h, "registered": True, "registry_entry": e["id"],
            "registry_commit": commit, **budgets}


def _self_test() -> int:
    import tempfile

    import json as _json0

    ok: dict[str, bool] = {}
    ok["tiers"] = (tier_of("RA-classic-60") == "EXPLORE" and tier_of("DEV-synth-v1") == "EXPLORE"
                   and tier_of(LAF_229) == "CONFIRM" and tier_of("SMIYC-OT-val-30") == "CONFIRM"
                   and tier_of("SMIYC-AT-val-10") == "CONFIRM" and tier_of("LaF-NoKnown") == "FINAL"
                   and tier_of("SOS-test") == "FINAL")
    fs_aliases = ("FS-LaF", "FS-LaF val", "FS_LaF", "fs laf", "FSLaF", "fs-laf-val", "FS-LostAndFound",
                  "Fishyscapes-LaF", "fishyscapes_lostandfound", "FS-val", "data/FS/LaF", "HOLDOUT_SEALED.tar.age")
    ok["fs_laf_final"] = all(tier_of(a) == "FINAL" for a in fs_aliases)
    for _m in sorted((WS / "manifests").glob("*.json")):  # no false FINAL on the real EXPLORE/CONFIRM manifests
        if _m.name in ("immutable_hashes.json", "local_archives.json", "third_party_pins.json"):
            continue
        try:
            _sp0 = _json0.loads(_m.read_text(encoding="utf-8")).get("split")
        except Exception:  # noqa: BLE001
            continue
        if isinstance(_sp0, str) and (tier_of(_sp0) == "FINAL" or is_final_text(str(_m))):
            ok[f"manifest_not_final:{_m.name}"] = False
    import json as _json
    for _m in sorted((WS / "manifests").glob("*.json")):  # every real manifest split name (audit #59)
        try:
            _sp = _json.loads(_m.read_text(encoding="utf-8")).get("split")
        except Exception:  # noqa: BLE001
            continue
        if isinstance(_sp, str) and "laf" in _sp.lower() and tier_of(_sp) == "EXPLORE":
            ok[f"manifest_laf_not_explore:{_m.name}"] = False
    ok["laf1030_confirm"] = tier_of("LaF-trainValid-1030") == "CONFIRM" and tier_of("LaF-train-valid-1030") == "CONFIRM"
    cfg = {"experiment_id": "E05", "x": 1}
    h = config_sha256(cfg)
    ok["hash_order_invariant"] = h == config_sha256({"x": 1, "experiment_id": "E05"})
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td) / "01_AI_WORKSPACE"  # mirror the real layout: git root = parent of the workspace
        ws.mkdir()
        run = lambda *a: subprocess.run(["git", "-C", td, *a], capture_output=True, text=True, check=True)  # noqa: E731
        run("init", "-q")
        run("config", "user.email", "t@t"); run("config", "user.name", "t")
        (ws / "configs/method").mkdir(parents=True)
        reg = {"schema": SCHEMA, "entries": [
            {"id": "E05-OT", "split": "SMIYC-OT-val-30", "prereg_slot": 3, "config": cfg, "config_sha256": h,
             "prospective": True, "consumes_laf_budget": False},
            {"id": "E02-OT", "split": "SMIYC-OT-val-30", "prereg_slot": 1, "config": {"e": 2},
             "config_sha256": config_sha256({"e": 2}), "prospective": False, "consumes_laf_budget": False}],
            "selection_decisions": []}
        p = ws / REGISTRY_REL
        p.write_text(json.dumps(reg), encoding="utf-8")
        run("add", "-A"); run("commit", "-qm", "reg")
        r = require_registered("SMIYC-OT-val-30", cfg, ws)
        ok["registered_ok"] = r["registered"] and r["registry_entry"] == "E05-OT"
        ok["explore_noop"] = not require_registered("RA-classic-60", {"y": 1}, ws)["registered"]

        def refused(fn: Any) -> bool:
            try:
                fn()
            except GovernanceError:
                return True
            return False

        ok["unregistered_refused"] = refused(lambda: require_registered("SMIYC-OT-val-30", {"y": 1}, ws))
        ok["wrong_split_refused"] = refused(lambda: require_registered(LAF_229, cfg, ws))
        ok["retro_rerun_refused"] = refused(lambda: require_registered("SMIYC-OT-val-30", {"e": 2}, ws))
        ok["final_refused"] = refused(lambda: require_registered("HOLDOUT-LaF", cfg, ws))
        # an uncommitted registration (written after HEAD) must not count
        reg["entries"].append({"id": "late", "split": LAF_229, "prereg_slot": 4, "config": {"z": 1},
                               "config_sha256": config_sha256({"z": 1}), "prospective": True,
                               "consumes_laf_budget": True})
        p.write_text(json.dumps(reg), encoding="utf-8")
        ok["uncommitted_refused"] = refused(lambda: require_registered(LAF_229, {"z": 1}, ws))
        run("checkout", "--", f"01_AI_WORKSPACE/{REGISTRY_REL}")
        over = dict(reg, entries=[{"id": f"c{i}", "split": LAF_229, "prereg_slot": i, "config": {"i": i},
                                   "config_sha256": config_sha256({"i": i}), "prospective": True,
                                   "consumes_laf_budget": True} for i in range(10)])
        ok["laf_budget_enforced"] = refused(lambda: check_budgets(over))
        ok["select_budget_enforced"] = refused(lambda: check_budgets(dict(reg, selection_decisions=[1, 2, 3])))
        bad = dict(reg, entries=[dict(reg["entries"][0], config={"tampered": True})])
        ok["tampered_hash_refused"] = refused(lambda: check_budgets(bad))
    good = all(ok.values())
    print(json.dumps({"governance_self_test": "PASS" if good else "FAIL", **ok}))
    return 0 if good else 1


if __name__ == "__main__":
    import sys

    raise SystemExit(_self_test() if "--self-test" in sys.argv else 2)
