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
                                         "fsstatic", "hold0ut",
                                         # audit #61 corr. 2: SOS spelled out ("Street Obstacle Sequences", any case /
                                         # separator, singular or plural, "StreetObstacleSeq")
                                         "streetobstacle", "obstaclesequence")
FINAL_WORDS: Final[frozenset[str]] = frozenset({"fs", "sos"})  # whole tokens only (too short for substring match)
REGISTERED_MANIFEST_DIR: Final[str] = "manifests"
HASHES_REL: Final[str] = "manifests/immutable_hashes.json"


class GovernanceError(RuntimeError):
    pass


def _words(s: str) -> list[str]:
    """Lower-case alnum tokens; runs of single-character tokens are joined ("S.O.S." / "s o s" / "S_O_S" -> "sos")."""
    out: list[str] = []
    run = ""
    for w in (w for w in re.split(r"[^a-z0-9]+", s.lower()) if w):
        if len(w) == 1:
            run += w
            continue
        if run:
            out.append(run)
            run = ""
        out.append(w)
    if run:
        out.append(run)
    return out


def is_final_text(text: str) -> bool:
    """True if a split name / path / tag names a FINAL (HOLDOUT / SOS) set under any spelling (default-deny).

    Audit #62 corr. 1: also checked per path component, so a dotted / spaced alias next to a digit-only component
    ("S.O.S./0/frame.png" used to join into "sos0") is still FINAL.
    """
    s = str(text).lower()
    if any(t in s for t in FINAL_TOKENS):
        return True
    for part in (s, *(c for c in re.split(r"[/\\]+", s) if c)):
        words = _words(part)
        compact = "".join(words)
        if any(t in compact for t in FINAL_COMPACT) or any(w in FINAL_WORDS for w in words):
            return True
        run = ""  # consecutive single-letter tokens, digits ignored: "s.o.s.0" / "s0o0s" -> "sos"
        for w in (w for w in re.split(r"[^a-z]+", part) if w):
            run = run + w if len(w) == 1 else ""
            if "sos" in run:
                return True
    return False


def _final_paths_in(obj: Any, ws: Path) -> list[str]:
    """Every string field of a manifest item that names (or, via symlinks, resolves into) a FINAL location."""
    hits: list[str] = []
    if isinstance(obj, dict):
        for v in obj.values():
            hits += _final_paths_in(v, ws)
    elif isinstance(obj, list):
        for v in obj:
            hits += _final_paths_in(v, ws)
    elif isinstance(obj, str):
        if is_final_text(obj):
            hits.append(obj)
        elif "/" in obj:
            p = Path(obj) if Path(obj).is_absolute() else ws / obj
            try:
                if p.exists() and is_final_text(str(p.resolve())):
                    hits.append(f"{obj} -> {p.resolve()}")
            except OSError:
                pass
    return hits


def _registered_manifests(ws: Path) -> dict[str, str]:
    d = json.loads((ws / HASHES_REL).read_text(encoding="utf-8"))
    return {rel: sha for rel, sha in d["roots"]["manifests"]["files"].items()
            if rel != HASHES_REL and rel.endswith(".json")}


_ID_MIN_SUBSTR: Final[int] = 8  # protected image_ids shorter than this match exactly, never as substrings
_PROTECTED_MEMO: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
_FILE_SHA_MEMO: dict[tuple[str, int, int], str] = {}


def _file_sha256(p: Path) -> str:
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _FILE_SHA_MEMO:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _FILE_SHA_MEMO[key] = h.hexdigest()
    return _FILE_SHA_MEMO[key]


def _resolve(v: str, ws: Path) -> Path:
    p = Path(v)
    return (p if p.is_absolute() else ws / p).resolve()


def protected_frames(ws: Path = WS) -> dict[str, dict[str, str]]:
    """Audit #62 corr. 1: identity index of every frame of every registered CONFIRM manifest (LaF-229, LaF-1030,
    SMIYC OT-30 / AT-10), keyed independently of split names: resolved image / label paths, declared image / label
    content SHA-256 and image_ids (lower-case). Values = owning split. Built from ``immutable_hashes.json``-verified
    manifests only (a modified manifest is refused before it can shrink the index)."""
    reg = _registered_manifests(ws)
    memo_key = (str(ws.resolve()), hashlib.sha256(json.dumps(reg, sort_keys=True).encode()).hexdigest())
    if memo_key in _PROTECTED_MEMO:
        return _PROTECTED_MEMO[memo_key]
    idx: dict[str, dict[str, str]] = {"path": {}, "sha256": {}, "image_id": {}}
    for rel, want in reg.items():
        raw = (ws / rel).read_bytes()
        if hashlib.sha256(raw).hexdigest() != want:
            raise GovernanceError(f"{rel}: SHA-256 != registered (manifest modified; protected-frame index refused)")
        mj = json.loads(raw)
        if not isinstance(mj, dict) or not isinstance(mj.get("items"), list):
            continue
        sp = str(mj.get("split", ""))
        if tier_of(sp) != "CONFIRM":
            continue
        for it in mj["items"]:
            for k in ("image", "label"):
                if isinstance(it.get(k), str):
                    idx["path"][str(_resolve(it[k], ws))] = sp
            for k in ("sha256", "label_sha256"):
                if isinstance(it.get(k), str) and len(it[k]) == 64:
                    idx["sha256"][it[k].lower()] = sp
            if it.get("image_id"):
                idx["image_id"][str(it["image_id"]).lower()] = sp
    _PROTECTED_MEMO[memo_key] = idx
    return idx


def confirm_frames_in(items: list[Any], ws: Path = WS, *, hash_files: bool = True) -> list[str]:
    """Every item that IS a protected CONFIRM frame under another name: same resolved path (incl. symlinks / hard
    renames of the manifest), same declared or actual image content SHA-256 (copies under any file name), same
    image_id, or a file stem containing a protected image_id (renamed copies keeping the LaF sequence id)."""
    idx = protected_frames(ws)
    long_ids = [i for i in idx["image_id"] if len(i) >= _ID_MIN_SUBSTR]
    hits: list[str] = []
    for n, it in enumerate(items):
        if not isinstance(it, dict):
            continue
        why = None
        iid = str(it.get("image_id", "")).lower()
        if iid and iid in idx["image_id"]:
            why = f"image_id {iid} of {idx['image_id'][iid]}"
        for k in ("sha256", "label_sha256", "base_image_sha256", "base_label_sha256"):
            v = it.get(k)
            if why is None and isinstance(v, str) and v.lower() in idx["sha256"]:
                why = f"{k} of {idx['sha256'][v.lower()]}"
        for k, v in it.items():
            if why is not None or not isinstance(v, str) or "/" not in v:
                continue
            rp = _resolve(v, ws)
            if str(rp) in idx["path"]:
                why = f"{k} path of {idx['path'][str(rp)]}"
                break
            stem = Path(v).name.lower()
            sub = next((i for i in long_ids if i in stem), None)
            if sub is not None:
                why = f"{k} file name contains image_id {sub} of {idx['image_id'][sub]}"
                break
            if hash_files and k in ("image", "label", "base_image", "base_label") and rp.is_file():
                fs = _file_sha256(rp)
                if fs in idx["sha256"]:
                    why = f"{k} content SHA-256 of {idx['sha256'][fs]}"
                    break
        if why is not None:
            hits.append(f"item {n}: {why}")
    return hits


def check_manifest_identity(manifest_path: str | Path, split: str | None = None, ws: Path = WS) -> dict[str, Any]:
    """Audit #61 corr. 2: verify WHAT is evaluated before the evaluation, not only the split label it claims.

    Refuses (GovernanceError) when: the manifest path, its ``split`` / ``name`` / ``dataset`` or ANY item string
    (image / label / base paths, incl. symlink targets) is FINAL under any alias; a manifest under ``manifests/`` whose
    SHA-256 differs from ``manifests/immutable_hashes.json``; a split name owned by a registered manifest that is
    claimed by another file (spoofed identity); a CONFIRM split whose manifest is not registered; ``split`` given but
    different from the manifest's own ``split``.
    """
    import hashlib as _h

    mp = Path(manifest_path)
    mp = mp if mp.is_absolute() else ws / mp
    raw = mp.read_bytes()
    sha = _h.sha256(raw).hexdigest()
    mj = json.loads(raw)
    if not isinstance(mj, dict) or not isinstance(mj.get("items"), list):
        raise GovernanceError(f"{mp}: not a roadobs manifest (dict with 'items')")
    msplit = str(mj.get("split", ""))
    if split is not None and split != msplit:
        raise GovernanceError(f"split {split!r} != manifest split {msplit!r} ({mp.name})")
    named = [str(mp), str(mp.resolve()), msplit, *(str(mj[k]) for k in ("name", "dataset") if mj.get(k))]
    bad = [t for t in named if is_final_text(t)] + _final_paths_in(mj["items"], ws)[:5]
    if bad:
        raise GovernanceError(f"{mp.name}: FINAL (HOLDOUT/SOS) content refused: {bad[:5]}")
    try:
        rel = mp.resolve().relative_to(ws.resolve()).as_posix()
    except ValueError:
        rel = str(mp)
    reg = _registered_manifests(ws)
    by_split: dict[str, str] = {}
    for r in reg:
        try:
            doc = json.loads((ws / r).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        # only manifests (dict with 'items') own a split; DEC-010's train_cal_v1_slot_pins.json also carries
        # "split": "TRAIN-CAL-v1" and must not take it over from the frozen TRAIN-CAL manifest
        if isinstance(doc, dict) and isinstance(doc.get("items"), list):
            by_split[str(doc.get("split"))] = r
    registered = rel in reg
    if rel.startswith(f"{REGISTERED_MANIFEST_DIR}/") and not registered:
        raise GovernanceError(f"{rel}: manifest under manifests/ is not in {HASHES_REL} (unregistered identity)")
    if registered and reg[rel] != sha:
        raise GovernanceError(f"{rel}: SHA-256 {sha[:12]} != registered {reg[rel][:12]} (manifest modified)")
    if msplit in by_split and by_split[msplit] != rel:
        raise GovernanceError(f"split {msplit!r} belongs to {by_split[msplit]}; {rel} claims it (spoofed identity)")
    tier = tier_of(msplit)
    if tier == "CONFIRM" and not registered:
        raise GovernanceError(f"{msplit} is CONFIRM but {rel} is not a registered manifest")
    if not (tier == "CONFIRM" and registered):  # audit #62 corr. 1: identity by frame, not by name
        hits = confirm_frames_in(mj["items"], ws)
        if hits:
            raise GovernanceError(f"{rel} (split {msplit!r}, tier {tier}) contains {len(hits)} CONFIRM frame(s) under "
                                  f"another identity (renamed / copied CONFIRM manifest refused): {hits[:3]}")
    return {"manifest": rel, "manifest_sha256": sha, "manifest_registered": registered,
            "manifest_n_items": len(mj["items"]), "manifest_split": msplit, "manifest_tier": tier}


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


def require_registered(split: str, config: dict[str, Any], ws: Path = WS,
                       manifest_path: str | Path | None = None) -> dict[str, Any]:
    """EXPLORE -> no-op record; CONFIRM -> the committed registry must contain this exact (split, config hash).

    With ``manifest_path`` the manifest identity (SHA-256 vs ``immutable_hashes.json``, FINAL item paths, split-name
    ownership) is verified first (audit #61 corr. 2) and recorded in the returned governance record.
    """
    tier = tier_of(split)
    h = config_sha256(config)
    if tier == "FINAL":
        raise GovernanceError(f"{split}: FINAL tier (HOLDOUT/SOS) is sealed until V2_FINAL_FREEZE")
    ident = check_manifest_identity(manifest_path, split, ws) if manifest_path is not None else {}
    if tier == "EXPLORE":
        return {"tier": tier, "config_sha256": h, "registered": False, **ident}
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
            "registry_commit": commit, **budgets, **ident}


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
    # audit #61 corr. 2: SOS spelled out / dotted / spaced (both were EXPLORE before)
    sos_aliases = ("Street Obstacle Sequences", "street_obstacle_sequences", "StreetObstacleSequences",
                   "street-obstacle-seq", "Street Obstacle Sequence", "S.O.S.", "S.O.S", "s o s", "S-O-S", "S_O_S",
                   "data/S.O.S/frame.png", "SOS", "sos_test", "data/SOS_SEALED.tar.age")
    ok["sos_aliases_final"] = all(tier_of(a) == "FINAL" for a in sos_aliases)
    ok["sos_cache_refused"] = True
    try:
        from roadobs.cache_io import CachePolicyError, check_split_allowed
        for a in sos_aliases:
            try:
                check_split_allowed(a)
                ok["sos_cache_refused"] = False
            except CachePolicyError:
                pass
    except ImportError:
        ok["sos_cache_refused"] = False
    ok["no_false_final"] = not any(is_final_text(t) for t in (
        "RA-classic-60", "DEV-synth-v1", "TRAIN-CAL-v1", "LaF-train-G2-stride5-229", "SMIYC-OT-val-30",
        "frankfurt_000000_000294_dsv1", "data/Cityscapes/leftImg8bit/train/strasbourg/x.png", "a_b", "x/y"))
    # manifest identity on the real workspace: every registered manifest + the TRAIN-CAL manifest pass
    real = [*sorted(_registered_manifests(WS)), "results/v2/train_cal_v1.manifest.json"]
    for rel in real:
        if not (WS / rel).is_file() or not isinstance(json.loads((WS / rel).read_text(encoding="utf-8")).get("items"),
                                                      list):
            continue  # local_archives / third_party_pins: registered, but not evaluation manifests
        if rel.startswith("results/") and (WS / "manifests" / Path(rel).name).is_file():
            # DEC-010: the frozen copy in manifests/ owns TRAIN-CAL-v1, the results/v2 copy is now a spoofed identity
            try:
                check_manifest_identity(rel)
                ok[f"identity_unfrozen_copy_refused:{rel}"] = False
            except GovernanceError as e:
                ok[f"identity_unfrozen_copy_refused:{rel}"] = "spoofed identity" in str(e)
            continue
        try:
            idn = check_manifest_identity(rel)
            ok[f"identity_ok:{rel}"] = idn["manifest_registered"] == rel.startswith("manifests/")
        except GovernanceError as e:
            print(f"identity FAIL {rel}: {e}")
            ok[f"identity_ok:{rel}"] = False
    with tempfile.TemporaryDirectory() as td:
        tw = Path(td)
        (tw / "manifests").mkdir()
        (tw / "data/ok").mkdir(parents=True)
        (tw / "data/SOS_x").mkdir(parents=True)
        (tw / "data/ok/a.png").write_bytes(b"a")
        (tw / "data/SOS_x/b.png").write_bytes(b"b")
        (tw / "data/ok/link.png").symlink_to(tw / "data/SOS_x/b.png")

        (tw / "data/ok/l.png").write_bytes(b"l")

        def man(rel: str, split: str, img: str, iid: str = "a") -> str:
            (tw / rel).parent.mkdir(parents=True, exist_ok=True)
            (tw / rel).write_text(json.dumps({"split": split, "items": [{"image": img, "image_id": iid}]}))
            return rel

        reg_rel = man("manifests/dev.json", "DEV-synth-v1", "data/ok/a.png")
        laf_rel = man("manifests/laf.json", LAF_229, "data/ok/l.png", "l")
        (tw / HASHES_REL).write_text(json.dumps({"roots": {"manifests": {"files": {
            reg_rel: hashlib.sha256((tw / reg_rel).read_bytes()).hexdigest(),
            laf_rel: hashlib.sha256((tw / laf_rel).read_bytes()).hexdigest()}}}}))

        def refused_id(rel: str, split: str | None = None) -> bool:
            try:
                check_manifest_identity(rel, split, tw)
            except GovernanceError:
                return True
            return False

        ok["id_registered_ok"] = check_manifest_identity(reg_rel, "DEV-synth-v1", tw)["manifest_registered"]
        ok["id_confirm_registered_ok"] = check_manifest_identity(laf_rel, ws=tw)["manifest_tier"] == "CONFIRM"
        ok["id_split_mismatch_refused"] = refused_id(reg_rel, "RA-classic-60")
        ok["id_final_item_refused"] = refused_id(man("tmp/m1.json", "X-explore", "data/SOS_x/b.png"))
        try:  # the score cache refuses the same manifest by its item paths (innocent split name)
            from roadobs.cache_io import CachePolicyError as _CPE, check_split_allowed as _csa
            try:
                _csa("X-explore", tw / "tmp/m1.json")
                ok["cache_final_item_refused"] = False
            except _CPE:
                ok["cache_final_item_refused"] = True
        except ImportError:
            ok["cache_final_item_refused"] = False
        ok["id_symlink_final_refused"] = refused_id(man("tmp/m2.json", "X-explore", "data/ok/link.png"))
        ok["id_sos_split_refused"] = refused_id(man("tmp/m3.json", "Street Obstacle Sequences", "data/ok/a.png"))
        ok["id_spoofed_split_refused"] = refused_id(man("tmp/m4.json", "DEV-synth-v1", "data/ok/a.png"))
        ok["id_confirm_unregistered_refused"] = refused_id(man("tmp/m5.json", "LaF-other-12", "data/ok/a.png"))
        ok["id_unregistered_in_manifests_refused"] = refused_id(man("manifests/new.json", "X-new", "data/ok/a.png"))
        ok["id_explore_tmp_ok"] = not check_manifest_identity(man("tmp/m6.json", "X-explore", "data/ok/a.png"),
                                                              ws=tw)["manifest_registered"]
        ok["id_tmp_confirm_frame_refused"] = refused_id(man("tmp/m7.json", "X-explore", "data/ok/l.png", "zz"))
        # DEC-010 regression: a registered non-manifest json (slot pins, no 'items') carrying the same split, sorted
        # after the manifest, must not take the split over; a spoofing manifest is still refused
        pins_rel = "manifests/dev_slot_pins.json"
        (tw / pins_rel).write_text(json.dumps({"split": "DEV-synth-v1", "slots": {}}))
        rec = json.loads((tw / HASHES_REL).read_text())
        rec["roots"]["manifests"]["files"][pins_rel] = hashlib.sha256((tw / pins_rel).read_bytes()).hexdigest()
        (tw / HASHES_REL).write_text(json.dumps(rec))
        ok["id_pins_doc_does_not_own_split"] = check_manifest_identity(reg_rel, "DEV-synth-v1", tw)["manifest_registered"]
        ok["id_spoofed_split_refused_with_pins_doc"] = refused_id("tmp/m4.json")
        (tw / reg_rel).write_text(json.dumps({"split": "DEV-synth-v1", "items": []}) + " ")
        ok["id_modified_refused"] = refused_id(reg_rel)
    # real workspace, read-only: the DEC-010 frozen TRAIN-CAL manifest owns its split (EXPLORE, registered)
    try:
        r = check_manifest_identity("manifests/train_cal_v1.manifest.json", "TRAIN-CAL-v1")
        ok["real_traincal_manifest_identity_ok"] = r["manifest_registered"] and r["manifest_tier"] == "EXPLORE"
    except GovernanceError as exc:
        print(f"[governance] TRAIN-CAL identity refused: {exc}")
        ok["real_traincal_manifest_identity_ok"] = False
    # audit #62 corr. 1: renamed / copied CONFIRM manifests are refused on the REAL workspace, whatever they are called
    ok["sos_dotted_dir_final"] = all(is_final_text(t) for t in ("S.O.S./0/frame.png", "data/s.o.s/0/x.png",
                                                                "S0O0S/a.png", "x/S.O.S.0/y.png"))
    try:
        from roadobs.cache_io import CachePolicyError as _CPE2, check_split_allowed as _csa2
    except ImportError:
        _CPE2, _csa2 = None, None  # type: ignore[assignment]
    with tempfile.TemporaryDirectory(dir=WS / "results") as td:
        tdp = Path(td)
        if _csa2 is not None:
            mfin = tdp / "m_final.json"
            mfin.write_text(json.dumps({"split": "X-explore", "items": [{"image": "S.O.S./0/frame.png"}]}))
            try:
                _csa2("X-explore", mfin)
                ok["cache_sos_dotted_refused"] = False
            except _CPE2:
                ok["cache_sos_dotted_refused"] = True
        reg_real = _registered_manifests(WS)
        for rel in sorted(reg_real):
            mj = json.loads((WS / rel).read_text(encoding="utf-8"))
            if not isinstance(mj, dict) or tier_of(str(mj.get("split", ""))) != "CONFIRM":
                continue
            stem = Path(rel).stem
            variants = {
                "renamed": dict(mj, split="X-explore-renamed"),
                "renamed_no_ids": dict(mj, split="RA-copy", items=[{"image": it["image"]} for it in mj["items"]]),
                "id_only": dict(mj, split="X-ids", items=[{"image_id": it["image_id"], "image": "data/none.png"}
                                                          for it in mj["items"][:3]]),
            }
            for vn, vj in variants.items():
                mp_ = tdp / f"{stem}_{vn}.json"
                mp_.write_text(json.dumps(vj))
                ok[f"renamed_refused:{stem}:{vn}"] = refused_explore = False
                try:
                    check_manifest_identity(mp_)
                except GovernanceError:
                    refused_explore = True
                ok[f"renamed_refused:{stem}:{vn}"] = refused_explore
            if _csa2 is not None:
                try:
                    _csa2("X-explore-renamed", tdp / f"{stem}_renamed.json")
                    ok[f"cache_renamed_refused:{stem}"] = False
                except _CPE2:
                    ok[f"cache_renamed_refused:{stem}"] = True
            # a byte-identical copy of one CONFIRM image under an innocent name -> content SHA-256 hit
            src_img = _resolve(mj["items"][0]["image"], WS)
            if src_img.is_file():
                cp = tdp / f"innocent_{stem}{src_img.suffix}"
                cp.write_bytes(src_img.read_bytes())
                mc = tdp / f"{stem}_copied.json"
                mc.write_text(json.dumps({"split": "X-explore-copy", "items": [{"image": str(cp)}]}))
                ok[f"copied_image_refused:{stem}"] = False
                try:
                    check_manifest_identity(mc)
                except GovernanceError:
                    ok[f"copied_image_refused:{stem}"] = True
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
