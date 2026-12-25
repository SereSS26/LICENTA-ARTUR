"""DEC-008 compressed FP16 score-map cache (TRAIN / DEV / SELECT only; strictly forbidden on HOLDOUT / SOS).

Guarantees:
- Lives exclusively under gitignored ``01_AI_WORKSPACE/cache/score_maps/<split>/<tag>/``.
- Hard refusal if split or manifest path mentions ``holdout`` or ``sos``.
- Hard disk guard: refuses writes when free disk < 60 GiB or total ``cache/`` > 40 GiB, checked at init, **before
  every frame write** (running total + uncompressed upper bound of the next frame) and at finalize (audit #57).
- Deterministic SHA-256 cache key over ``(model_name, ckpt_sha256, manifest_sha256, preproc_spec,
  runner_code_sha256, extra[, git_sha])`` -> automatic invalidation on any code/ckpt/manifest drift. Schema ``v2``
  (audit #57) binds the writer's clean ``git_sha`` into the key; ``v1`` caches (written before #58, git_sha only
  in the meta) stay readable but readers must pin ``(cache_key, git_sha, frames_jsonl_sha256)`` -> see
  ``load_cache_meta(expected_cache_key=, expected_git_sha=, expected_frames_sha256=)``.
- Lossless with respect to official SMIYC evaluation (which casts scores to float16 in ``eval/smiyc_wrapper.py``).
- Never persists FP32 score maps on disk.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import io
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Final

import numpy as np

WORKSPACE_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
CACHE_ROOT: Final[Path] = WORKSPACE_ROOT / "cache"
SCORE_CACHE_ROOT: Final[Path] = CACHE_ROOT / "score_maps"
MIN_FREE_GIB: Final[float] = 60.0
MAX_CACHE_GIB: Final[float] = 40.0
FORBIDDEN_TOKENS: Final[tuple[str, ...]] = ("holdout", "sos", "laf-noknown", "noknown", "fishyscapes_lostandfound")
SCHEMA_V1: Final[str] = "roadobs.score_cache.fp16/v1"
SCHEMA_VERSION: Final[str] = "roadobs.score_cache.fp16/v2"  # v2 = git_sha inside the key payload
READABLE_SCHEMAS: Final[frozenset[str]] = frozenset({SCHEMA_V1, SCHEMA_VERSION})


class CachePolicyError(RuntimeError):
    """Raised when a cache read/write violates DEC-008 storage or split-isolation rules."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def read_regular_bytes(path: Path, what: str = "cache file") -> bytes:
    """Audit #72 corr. 1/3: read ``path`` exactly once and return the bytes that the caller both hashes and decodes.

    The final component is opened with ``O_NOFOLLOW`` (a symlinked npz / sidecar / meta is refused, so it cannot point
    a slot at bytes outside it) and ``O_NONBLOCK`` (a FIFO cannot block the open); a non-regular file is refused."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise CachePolicyError(f"{what} {path} is a symlink (refused: cache files must be regular files inside "
                                   "their slot, external npz symlink refused)") from exc
        raise
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise CachePolicyError(f"{what} {path} is not a regular file (refused)")
        return f.read()


def npz_name_for(image_id: str) -> str:
    """The writer's npz file name for ``image_id`` (``/`` -> ``__``); a frames.jsonl record must name exactly this."""
    return image_id.replace("/", "__") + ".npz"


def check_split_allowed(split: str, manifest_path: str | Path | None = None) -> None:
    """Refuse any FINAL-tier target (HOLDOUT = LaF-NoKnown + FS-LaF val, SOS) under every alias (audit #60 corr. 2).

    Checks the split name, the manifest path *and* the manifest's own ``split`` / ``name`` fields, both with the local
    substring list and with ``governance.is_final_text`` (separator-free FS-LaF / Fishyscapes / NoKnown aliases).
    """
    from roadobs.governance import is_final_text

    targets = [split]
    if manifest_path is not None:
        targets.append(str(manifest_path))
        mp = Path(manifest_path)
        if mp.is_file() and mp.suffix == ".json":
            try:
                mj = json.loads(mp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                mj = {}
            targets += [str(mj.get(k)) for k in ("split", "name", "dataset") if isinstance(mj, dict) and mj.get(k)]
            if isinstance(mj, dict) and isinstance(mj.get("items"), list):  # audit #61 corr. 2: item paths too
                from roadobs.governance import WS as _WS, _final_paths_in, confirm_frames_in, tier_of
                targets += _final_paths_in(mj["items"], _WS)[:5]
                # audit #62 corr. 1: a CONFIRM frame cached under a non-CONFIRM split label = laundering; refuse
                claimed = str(mj.get("split", split))
                if tier_of(claimed) != "CONFIRM" or tier_of(split) != "CONFIRM":
                    hits = confirm_frames_in(mj["items"], _WS)
                    if hits:
                        raise CachePolicyError(f"DEC-008/PREREG_V2: {mp.name} (split {claimed!r}) holds {len(hits)} "
                                               f"CONFIRM frame(s) under another identity: {hits[:3]}")
    for text in targets:
        low = text.lower()
        hit = next((tok for tok in FORBIDDEN_TOKENS if tok in low), None)
        if hit is not None or is_final_text(text):
            raise CachePolicyError(
                f"DEC-008 violation: persistent score cache forbidden for {text!r} (FINAL tier, matched {hit or 'alias'!r})"
            )


def dir_size_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def check_disk_guards(cache_root: Path = CACHE_ROOT, *, min_free_gib: float = MIN_FREE_GIB, max_cache_gib: float = MAX_CACHE_GIB) -> dict[str, float]:
    cache_root.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(cache_root).free / (2**30)
    used_gib = dir_size_bytes(cache_root) / (2**30)
    if free_gib < min_free_gib:
        raise CachePolicyError(f"DEC-008 disk guard: free space {free_gib:.1f} GiB < {min_free_gib:.1f} GiB")
    if used_gib > max_cache_gib:
        raise CachePolicyError(f"DEC-008 cache cap: cache dir {used_gib:.2f} GiB > {max_cache_gib:.1f} GiB")
    return {"free_gib": round(free_gib, 2), "cache_used_gib": round(used_gib, 3)}


def compute_cache_key(
    *,
    model_name: str,
    ckpt_sha256: dict[str, str] | str,
    manifest_sha256: str,
    preproc_spec: dict[str, Any],
    runner_code_sha256: str,
    extra: dict[str, Any] | None = None,
    git_sha: str | None = None,
) -> str:
    """``git_sha=None`` reproduces a legacy v1 key bit-exactly (verification only); new writers must pass it."""
    if git_sha is not None and (len(git_sha) != 40 or any(c not in "0123456789abcdef" for c in git_sha)):
        raise ValueError(f"git_sha must be a full 40-hex commit sha, got {git_sha!r}")
    payload = {
        "schema": SCHEMA_VERSION if git_sha is not None else SCHEMA_V1,
        "model_name": model_name,
        "ckpt_sha256": ckpt_sha256,
        "manifest_sha256": manifest_sha256,
        "preproc_spec": preproc_spec,
        "runner_code_sha256": runner_code_sha256,
        "extra": extra or {},
    }
    if git_sha is not None:
        payload["git_sha"] = git_sha
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_arrays(arrays: dict[str, np.ndarray], *, hw: tuple[int, int] | None = None) -> dict[str, np.ndarray]:
    if not arrays:
        raise ValueError("empty array dictionary")
    out: dict[str, np.ndarray] = {}
    for k, arr in arrays.items():
        a = np.asarray(arr)
        if a.ndim != 2:
            raise ValueError(f"cache array {k!r} must be 2D (H, W), got shape {a.shape}")
        if hw is not None and tuple(a.shape) != tuple(hw):
            raise ValueError(f"cache array {k!r} shape {a.shape} != expected {hw}")
        if np.issubdtype(a.dtype, np.floating):
            with np.errstate(over="ignore"):
                f16 = a.astype(np.float16)
            if not np.isfinite(f16).all():
                raise ValueError(f"cache array {k!r} contains non-finite values after float16 cast")
            out[k] = f16
        elif a.dtype in (np.bool_, np.uint8):
            out[k] = a
        else:
            raise ValueError(f"cache array {k!r} unsupported dtype {a.dtype} (allowed: float->fp16, bool, uint8)")
    return out


_SAFE_COMPONENT: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}")
_SLOT_FILES: Final = ("cache_meta.json", "frames.jsonl", ".cache_meta.tmp.json")


def slot_dir(cache_root: Path, split: str, tag: str) -> Path:
    """``cache_root/score_maps/<split>/<tag>`` for safe single path components only (audit #63 corr. 2: no
    ``--cache-tag ../..`` / absolute / separator / symlink escape out of the cache directory)."""
    for what, name in (("split", split), ("tag", tag)):
        if not isinstance(name, str) or not _SAFE_COMPONENT.fullmatch(name) or ".." in name:
            raise CachePolicyError(f"cache {what} {name!r} is not a safe path component ([A-Za-z0-9._+-], no '..')")
    base = cache_root / "score_maps"
    d = base / split / tag
    for p in (base / split, d):
        if p.is_symlink():
            raise CachePolicyError(f"cache slot component {p} is a symlink (refused)")
    try:
        d.resolve().relative_to(base.resolve())
    except ValueError as exc:
        raise CachePolicyError(f"cache slot {d} resolves outside {base}") from exc
    return d


def _claim_slot(d: Path, split: str, tag: str, cache_key: str) -> str | None:
    """One slot = one config (audit #63 corr. 2). An existing slot holding another ``cache_key`` (or frames of an
    unknown config) is refused on any non-EXPLORE split (use a new ``--cache-tag``); on EXPLORE it is purged before
    writing so two configs never share a slot. Returns the replaced key (EXPLORE) or None.

    Audit #66 corr. 2: a TRAIN-CAL slot with a committed pin (``train_cal_cache.SLOT_PINS``) is immutable: any write
    into it (other key, or same key re-run whose npz bytes would break the frames pin) is refused; use a new tag."""
    from roadobs.governance import tier_of

    if split == "TRAIN-CAL-v1":
        from roadobs.train_cal_cache import SLOT_PINS

        if tag in SLOT_PINS:
            raise CachePolicyError(f"TRAIN-CAL slot {split}/{tag} is pinned (cache_key {SLOT_PINS[tag]['cache_key'][:12]},"
                                   f" git {SLOT_PINS[tag]['git_sha'][:8]}); rewriting it is refused, use a new --cache-tag")
    meta = d / "cache_meta.json"
    old: str | None = None
    if meta.exists():
        try:
            old = str(json.loads(meta.read_text(encoding="utf-8")).get("cache_key"))
        except (OSError, ValueError):
            old = "<unreadable>"
        if old == cache_key:
            return None  # same config + same git sha: idempotent rewrite
    stale = [p for p in d.iterdir() if p.is_file() and (p.suffix == ".npz" or p.name in _SLOT_FILES)]
    if not stale:
        return None
    tier = tier_of(split)
    if tier != "EXPLORE":
        raise CachePolicyError(f"cache slot {split}/{tag} already holds {'cache_key ' + old[:12] if old else 'frames of an unknown config (no cache_meta.json)'}"
                               f" != {cache_key[:12]}; a distinct config on a {tier} split needs a new --cache-tag")
    for p in stale:
        p.unlink()
    print(f"[cache_io] EXPLORE slot {split}/{tag}: purged {len(stale)} stale file(s) of cache_key "
          f"{(old or 'unknown')[:12]}", file=sys.stderr, flush=True)
    return old or "unknown"


class ScoreCacheWriter:
    """Writes per-frame compressed FP16 .npz files + JSONL sidecar + verified cache_meta.json."""

    def __init__(
        self,
        *,
        split: str,
        tag: str,
        cache_key: str,
        manifest_path: Path | str,
        meta: dict[str, Any],
        git_sha: str,
        git_dirty: bool,
        cache_root: Path = CACHE_ROOT,
        min_free_gib: float = MIN_FREE_GIB,
        max_cache_gib: float = MAX_CACHE_GIB,
    ) -> None:
        check_split_allowed(split, manifest_path)
        if git_dirty:
            raise CachePolicyError("DEC-008: score caches are written only from a clean git tree (git_dirty=True)")
        if not git_sha or len(git_sha) != 40:
            raise CachePolicyError(f"DEC-008: writer git_sha must be a full commit sha, got {git_sha!r}")
        self.min_free_gib = min_free_gib
        self.max_cache_gib = max_cache_gib
        self.disk = check_disk_guards(cache_root, min_free_gib=min_free_gib, max_cache_gib=max_cache_gib)
        self.cache_root = cache_root
        self.dir = slot_dir(cache_root, split, tag)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.replaced_cache_key = _claim_slot(self.dir, split, tag, cache_key)
        self._used_bytes = dir_size_bytes(cache_root)  # exact running total (the guard dict is rounded)
        self.split = split
        self.tag = tag
        self.cache_key = cache_key
        self.meta_path = self.dir / "cache_meta.json"
        self.sidecar_path = self.dir / "frames.jsonl"
        self.meta: dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "split": split,
            "tag": tag,
            "cache_key": cache_key,
            "manifest": str(manifest_path),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **meta,
            "git_sha": git_sha,
            "git_dirty": False,
            "cache_key_binds_git_sha": True,
            **({"replaced_cache_key": self.replaced_cache_key} if self.replaced_cache_key else {}),
        }
        self._records: dict[str, dict[str, Any]] = {}

    def write_frame(
        self,
        image_id: str,
        arrays: dict[str, np.ndarray],
        *,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        safe_id = npz_name_for(image_id)[: -len(".npz")]
        if image_id in self._records or any(r["file"] == f"{safe_id}.npz" for r in self._records.values()):
            raise CachePolicyError(f"frame {image_id!r} (npz {safe_id}.npz) already written in this slot")
        clean = _validate_arrays(arrays)
        hw = list(next(iter(clean.values())).shape)
        dst = self.dir / f"{safe_id}.npz"
        tmp = self.dir / f".{safe_id}.tmp.npz"
        self._precheck_write(sum(int(v.nbytes) for v in clean.values()))
        np.savez_compressed(tmp, **clean)
        tmp.replace(dst)
        self._used_bytes += dst.stat().st_size
        rec = {
            "image_id": image_id,
            "file": dst.name,
            "hw": hw,
            "keys": {k: str(v.dtype) for k, v in clean.items()},
            "size_bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
            **(extra or {}),
        }
        self._records[image_id] = rec
        return rec

    def _precheck_write(self, upper_bound_bytes: int) -> None:
        """Cap + free-space guard BEFORE every write (audit #57): running cache total + the next frame's
        uncompressed size (an upper bound of the compressed .npz) must stay <= the cap."""
        cap = self.max_cache_gib * 2**30
        if self._used_bytes + upper_bound_bytes > cap:
            raise CachePolicyError(f"DEC-008 cache cap: {self._used_bytes / 2**30:.2f} GiB + next frame "
                                   f"{upper_bound_bytes / 2**20:.1f} MiB > {self.max_cache_gib:.1f} GiB")
        free_gib = shutil.disk_usage(self.cache_root).free / (2**30)
        if free_gib - upper_bound_bytes / 2**30 < self.min_free_gib:
            raise CachePolicyError(f"DEC-008 disk guard: free {free_gib:.1f} GiB < {self.min_free_gib:.1f} GiB")

    def finalize(self) -> Path:
        check_disk_guards(self.cache_root, min_free_gib=self.min_free_gib, max_cache_gib=self.max_cache_gib)
        ordered = [self._records[k] for k in sorted(self._records)]
        with open(self.sidecar_path, "w", encoding="utf-8") as f:
            for r in ordered:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        self.meta["n_frames"] = len(ordered)
        self.meta["total_bytes"] = sum(r["size_bytes"] for r in ordered)
        self.meta["frames_jsonl_sha256"] = sha256_file(self.sidecar_path)
        self.meta["finalized_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        tmp = self.dir / ".cache_meta.tmp.json"
        tmp.write_text(json.dumps(self.meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.meta_path)
        return self.meta_path


def load_cache_meta(
    cache_dir: Path,
    *,
    expected_cache_key: str | None = None,
    expected_git_sha: str | None = None,
    expected_frames_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Readers of results that matter (CONFIRM / SELECT) must pin all three ``expected_*`` values in a committed
    config (``configs/method/v2_confirm_registry.json``); any drift refuses the read.

    Audit #72 corr. 1 (P1): ``cache_meta.json`` and ``frames.jsonl`` are each read once (``read_regular_bytes``, no
    symlinks) and the frames SHA-256 is checked on the very bytes that are parsed. Every record must be unique
    (``image_id``, ``file`` and npz ``sha256``), name exactly ``npz_name_for(image_id)`` and be a regular non-symlink
    file in ``cache_dir``; the record count must equal ``n_frames`` (and ``total_bytes`` the summed sizes). The returned
    dict keeps the frames.jsonl line order (the order of the hashed bytes)."""
    meta_path = cache_dir / "cache_meta.json"
    sidecar_path = cache_dir / "frames.jsonl"
    if cache_dir.is_symlink():
        raise CachePolicyError(f"score cache directory {cache_dir} is a symlink (refused)")
    if not meta_path.exists() or not sidecar_path.exists():
        raise FileNotFoundError(f"incomplete score cache at {cache_dir}")
    meta = json.loads(read_regular_bytes(meta_path, "cache_meta.json").decode("utf-8"))
    if not isinstance(meta, dict):
        raise CachePolicyError(f"cache_meta.json in {cache_dir} is not a JSON object")
    check_split_allowed(str(meta.get("split", "")), cache_dir)  # reader-side FINAL refusal (audit #60 corr. 2)
    if meta.get("manifest"):
        check_split_allowed(str(meta.get("split", "")), str(meta["manifest"]))
    if meta.get("schema") not in READABLE_SCHEMAS:
        raise CachePolicyError(f"unsupported cache schema {meta.get('schema')!r}")
    if expected_cache_key is not None and meta.get("cache_key") != expected_cache_key:
        raise CachePolicyError(
            f"cache_key mismatch (auto-invalidated): got {meta.get('cache_key')} != expected {expected_cache_key}"
        )
    if expected_git_sha is not None and meta.get("git_sha") != expected_git_sha:
        raise CachePolicyError(f"cache git_sha mismatch: got {meta.get('git_sha')} != expected {expected_git_sha}")
    if str(meta.get("git_dirty")).lower() not in ("false", "0"):
        raise CachePolicyError(f"cache written from a dirty tree (git_dirty={meta.get('git_dirty')!r})")
    if expected_frames_sha256 is not None and meta.get("frames_jsonl_sha256") != expected_frames_sha256:
        raise CachePolicyError(f"frames.jsonl pin mismatch: {meta.get('frames_jsonl_sha256')} != {expected_frames_sha256}")
    side = read_regular_bytes(sidecar_path, "frames.jsonl")  # one read: hashed bytes == parsed bytes
    if hashlib.sha256(side).hexdigest() != meta.get("frames_jsonl_sha256"):
        raise CachePolicyError(f"frames.jsonl SHA-256 mismatch in {cache_dir}")
    by_id: dict[str, dict[str, Any]] = {}
    files: set[str] = set()
    shas: set[str] = set()
    for line in side.decode("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not isinstance(r, dict) or not isinstance(r.get("image_id"), str) or not r["image_id"]:
            raise CachePolicyError(f"frames.jsonl in {cache_dir}: record without a string image_id: {str(r)[:120]}")
        iid = r["image_id"]
        check_record_file(r, cache_dir)
        sha = r.get("sha256")
        if iid in by_id:
            raise CachePolicyError(f"frames.jsonl in {cache_dir}: duplicate image_id {iid!r}")
        if r["file"] != npz_name_for(iid):
            raise CachePolicyError(f"frames.jsonl in {cache_dir}: {iid!r} names {r['file']!r} != its own npz "
                                   f"{npz_name_for(iid)!r} (record -> npz binding refused)")
        if r["file"] in files:
            raise CachePolicyError(f"frames.jsonl in {cache_dir}: npz {r['file']!r} shared by two records")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise CachePolicyError(f"frames.jsonl in {cache_dir}: {iid!r} sha256 {sha!r} is not 64 hex")
        if sha in shas:
            raise CachePolicyError(f"frames.jsonl in {cache_dir}: npz sha256 {sha[:12]} shared by two records "
                                   f"(duplicated frame bytes refused, at {iid!r})")
        files.add(r["file"])
        shas.add(sha)
        by_id[iid] = r
    try:
        n_meta = int(meta.get("n_frames", -1))
    except (TypeError, ValueError):
        n_meta = -1
    if n_meta != len(by_id):
        raise CachePolicyError(f"{cache_dir}: frames.jsonl holds {len(by_id)} records != cache_meta n_frames "
                               f"{meta.get('n_frames')!r}")
    if "total_bytes" in meta and meta["total_bytes"] != sum(int(r.get("size_bytes", -1)) for r in by_id.values()):
        raise CachePolicyError(f"{cache_dir}: cache_meta total_bytes != sum of frames.jsonl size_bytes")
    return meta, by_id


_RECORD_FILE_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*\.npz$")


def check_record_file(rec: dict[str, Any], cache_dir: Path) -> Path:
    """Audit #71 corr. 3 (P2): a frames.jsonl record names a bare ``<name>.npz`` INSIDE its cache/slot directory (the
    writer stores ``dst.name``). Absolute paths, ``..``, sub-directories, separators and hidden names are refused, so a
    rewritten sidecar cannot point a reader at an npz outside the slot.

    Audit #72 corr. 3 (P2): the entry itself must be a regular file, never a symlink (``lstat`` here; the read is
    ``O_NOFOLLOW`` in ``read_cached_frame``), so a symlink in the slot cannot point at an npz outside it. The mutation
    sims hardlink the real npz (same inode, regular file) instead of symlinking it."""
    f = rec.get("file")
    if not isinstance(f, str) or not _RECORD_FILE_RE.fullmatch(f) or Path(f).name != f or ".." in f:
        raise CachePolicyError(f"frames.jsonl record {rec.get('image_id')!r}: npz path {f!r} is not a bare *.npz "
                               f"inside {cache_dir} (external npz path refused)")
    p = cache_dir / f
    try:
        st = os.lstat(p)
    except FileNotFoundError as exc:
        raise CachePolicyError(f"frames.jsonl record {rec.get('image_id')!r}: npz {p} is missing") from exc
    if stat.S_ISLNK(st.st_mode):
        raise CachePolicyError(f"frames.jsonl record {rec.get('image_id')!r}: npz {p} is a symlink (external npz "
                               "symlink refused)")
    if not stat.S_ISREG(st.st_mode):
        raise CachePolicyError(f"frames.jsonl record {rec.get('image_id')!r}: npz {p} is not a regular file")
    return p


_NPZ_SHA_VERIFIED = [0]  # audit #68 corr. 2: per-process count of npz SHA-256 checks passed at read


def npz_sha_verified_count() -> int:
    """Number of ``read_cached_frame`` calls in this process whose npz SHA-256 was checked and matched; every run
    that reads the cache logs it as ``n_npz_sha_verified_at_read``."""
    return _NPZ_SHA_VERIFIED[0]


def read_cached_frame(cache_dir: Path, rec: dict[str, Any], *, verify_sha: bool = True) -> dict[str, np.ndarray]:
    p = check_record_file(rec, cache_dir)
    # one O_NOFOLLOW read: the SHA-256 is checked on the very bytes that are decoded (no hash-then-reopen window,
    # no symlink swapped in between the lstat above and the open)
    data = read_regular_bytes(p, "cached npz")
    if verify_sha:
        if hashlib.sha256(data).hexdigest() != rec["sha256"]:
            raise CachePolicyError(f"SHA-256 mismatch on cached frame {p}")
        _NPZ_SHA_VERIFIED[0] += 1
    src: Any = io.BytesIO(data)
    with np.load(src) as z:
        out = {k: z[k] for k in z.files}
    for k, arr in out.items():
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            raise CachePolicyError(f"non-finite value in cached {p}:{k}")
    return out


def _self_test() -> int:
    checks: list[tuple[str, bool]] = []

    def chk(name: str, cond: bool) -> None:
        checks.append((name, bool(cond)))
        if not cond:
            raise AssertionError(f"self-test failed: {name}")

    # 1. Forbidden split/path refusals
    for bad in ("HOLDOUT", "holdout_laf", "SOS", "sos_external", "LaF-NoKnown", "FS-LaF", "FS-LaF val", "FS_LaF",
                "fs laf", "FSLaF", "FS-LostAndFound", "Fishyscapes-LaF", "data/FS/LaF/val"):
        refused = False
        try:
            check_split_allowed(bad)
        except CachePolicyError:
            refused = True
        chk(f"refuse_{bad}", refused)

    # 1b. manifest whose *content* names FS-LaF behind an innocuous path is refused; real manifests are allowed
    with tempfile.TemporaryDirectory() as td_m:
        mpath = Path(td_m) / "dev_split.json"
        mpath.write_text(json.dumps({"split": "FS-LaF val", "items": []}), encoding="utf-8")
        refused = False
        try:
            check_split_allowed("dev_split", mpath)
        except CachePolicyError:
            refused = True
        chk("refuse_manifest_content_fs_laf", refused)
    for real in sorted((WORKSPACE_ROOT / "manifests").glob("*.json")):
        if real.name in ("immutable_hashes.json", "local_archives.json", "third_party_pins.json"):
            continue
        sp = json.loads(real.read_text(encoding="utf-8")).get("split", real.stem)
        try:
            check_split_allowed(str(sp), real)
            chk(f"allow_{real.name}", True)
        except CachePolicyError:
            chk(f"allow_{real.name}", False)

    # 2. Deterministic cache key sensitivity
    k1 = compute_cache_key(model_name="flowclas", ckpt_sha256="aaa", manifest_sha256="bbb", preproc_spec={"div": 14}, runner_code_sha256="ccc")
    k2 = compute_cache_key(model_name="flowclas", ckpt_sha256="aaa", manifest_sha256="bbb", preproc_spec={"div": 14}, runner_code_sha256="ccc")
    k3 = compute_cache_key(model_name="flowclas", ckpt_sha256="aad", manifest_sha256="bbb", preproc_spec={"div": 14}, runner_code_sha256="ccc")
    chk("key_deterministic", k1 == k2)
    chk("key_invalidates_on_ckpt_change", k1 != k3)
    g1, g2 = "a" * 40, "b" * 40
    kg1 = compute_cache_key(model_name="flowclas", ckpt_sha256="aaa", manifest_sha256="bbb", preproc_spec={"div": 14},
                            runner_code_sha256="ccc", git_sha=g1)
    kg2 = compute_cache_key(model_name="flowclas", ckpt_sha256="aaa", manifest_sha256="bbb", preproc_spec={"div": 14},
                            runner_code_sha256="ccc", git_sha=g2)
    chk("v2_key_binds_git_sha", kg1 != kg2 and kg1 != k1)
    # legacy v1 key formula unchanged (bit-exact vs the RA-60 UEM cache written at fb261d8, if present)
    legacy = SCORE_CACHE_ROOT / "RA-classic-60" / "uem_dd_z1_fp32" / "cache_meta.json"
    if legacy.exists():
        lm = json.loads(legacy.read_text(encoding="utf-8"))
        rk = compute_cache_key(model_name="UEM-D-D", ckpt_sha256=lm["ckpt_sha256"],
                               manifest_sha256=sha256_file(WORKSPACE_ROOT / lm["manifest"]), preproc_spec=lm["preproc"],
                               runner_code_sha256=json.dumps(lm["code_sha256"], sort_keys=True),
                               extra={"channels": lm["channels"]})
        chk("legacy_v1_key_recomputes", rk == lm["cache_key"])
    bad_sha = False
    try:
        compute_cache_key(model_name="m", ckpt_sha256="a", manifest_sha256="b", preproc_spec={}, runner_code_sha256="c",
                          git_sha="abc123")
    except ValueError:
        bad_sha = True
    chk("short_git_sha_refused", bad_sha)

    # 3. Round-trip + fp16 cast + tamper detection + invalidation + disk guard check
    with tempfile.TemporaryDirectory(prefix="roadobs_cache_test_") as td:
        root = Path(td)
        disk_guard_caught = False
        try:
            check_disk_guards(root, min_free_gib=1e6)
        except CachePolicyError:
            disk_guard_caught = True
        chk("disk_guard_enforced", disk_guard_caught)
        dirty_refused = False
        try:
            ScoreCacheWriter(split="DEV-test", tag="t0", cache_key=kg1, manifest_path="manifests/dev.json", meta={},
                             git_sha=g1, git_dirty=True, cache_root=root, min_free_gib=0.1)
        except CachePolicyError:
            dirty_refused = True
        chk("dirty_writer_refused", dirty_refused)
        w = ScoreCacheWriter(split="DEV-test", tag="t0", cache_key=k1, manifest_path="manifests/dev.json",
                             meta={"test": True}, git_sha=g1, git_dirty=False, cache_root=root, min_free_gib=0.1)
        s = np.linspace(-5.0, 5.0, 64 * 96, dtype=np.float32).reshape(64, 96)
        r = (s > 0).astype(np.bool_)
        rec = w.write_frame("img_001", {"score": s, "road": r})
        w.finalize()
        meta, by_id = load_cache_meta(w.dir, expected_cache_key=k1)
        chk("meta_n_frames", meta["n_frames"] == 1 and "img_001" in by_id)
        loaded = read_cached_frame(w.dir, by_id["img_001"])
        chk("fp16_exact_roundtrip", loaded["score"].dtype == np.float16 and np.array_equal(loaded["score"], s.astype(np.float16)))
        chk("bool_exact_roundtrip", loaded["road"].dtype == np.bool_ and np.array_equal(loaded["road"], r))

        # Key / git_sha / frames pin mismatch refused; full pin accepted
        for nm, kw in (("key_mismatch_refused", {"expected_cache_key": k3}),
                       ("git_sha_pin_refused", {"expected_git_sha": g2}),
                       ("frames_pin_refused", {"expected_frames_sha256": "0" * 64})):
            refused = False
            try:
                load_cache_meta(w.dir, **kw)
            except CachePolicyError:
                refused = True
            chk(nm, refused)
        mm, _ = load_cache_meta(w.dir, expected_cache_key=k1, expected_git_sha=g1,
                                expected_frames_sha256=meta["frames_jsonl_sha256"])
        chk("full_pin_accepted", mm["cache_key"] == k1 and mm["schema"] == SCHEMA_VERSION)

        # Cap enforced BEFORE a write (the frame never lands on disk)
        w_cap = ScoreCacheWriter(split="DEV-test", tag="tcap", cache_key=kg1, manifest_path="manifests/dev.json",
                                 meta={}, git_sha=g1, git_dirty=False, cache_root=root, min_free_gib=0.1,
                                 max_cache_gib=(w._used_bytes + 1000) / 2**30)
        cap_refused = False
        try:
            w_cap.write_frame("img_big", {"score": np.zeros((256, 256), np.float32)})
        except CachePolicyError:
            cap_refused = True
        chk("cap_refused_before_write", cap_refused and not (w_cap.dir / "img_big.npz").exists()
            and not (w_cap.dir / ".img_big.tmp.npz").exists())

        # Overflow / non-finite refused
        ovf_refused = False
        try:
            w.write_frame("img_ovf", {"score": np.full((8, 8), 1e6, dtype=np.float32)})
        except ValueError:
            ovf_refused = True
        chk("fp16_overflow_refused", ovf_refused)

        # Tamper detection
        fp = w.dir / rec["file"]
        raw_b = bytearray(fp.read_bytes())
        raw_b[-1] ^= 0xFF
        fp.write_bytes(bytes(raw_b))
        tamper_caught = False
        try:
            read_cached_frame(w.dir, by_id["img_001"], verify_sha=True)
        except CachePolicyError:
            tamper_caught = True
        chk("tamper_detected", tamper_caught)

        # audit #63 corr. 2: --cache-tag / split escape + one slot = one config
        def wr(split: str, tag: str, key: str) -> ScoreCacheWriter:
            return ScoreCacheWriter(split=split, tag=tag, cache_key=key, manifest_path="manifests/dev.json",
                                    meta={}, git_sha=g1, git_dirty=False, cache_root=root, min_free_gib=0.1)

        def pol_refused(fn: Any) -> bool:
            try:
                fn()
            except CachePolicyError:
                return True
            return False

        for bad_tag in ("../../escape", "..", "a/b", "/abs", "", "x..y", ".hidden", "t\n0"):
            chk(f"unsafe_tag_refused_{bad_tag!r}", pol_refused(lambda t=bad_tag: wr("DEV-test", t, kg1)))
        chk("unsafe_split_refused", pol_refused(lambda: wr("../score_maps2", "t9", kg1)))
        chk("no_escape_dir_created", not (root / "escape").exists() and not (root.parent / "escape").exists())
        outside = Path(td) / "outside"
        outside.mkdir()
        (root / "score_maps" / "DEV-test" / "lnk").symlink_to(outside, target_is_directory=True)
        chk("symlink_slot_refused", pol_refused(lambda: wr("DEV-test", "lnk", kg1)))
        laf = "LaF-train-G2-stride5-229"
        wl = wr(laf, "flowclas_official_sam", kg1)
        wl.write_frame("img_001", {"score": s})
        wl.finalize()
        chk("confirm_same_key_rewrite_ok", not pol_refused(lambda: wr(laf, "flowclas_official_sam", kg1)))
        chk("confirm_distinct_config_same_slot_refused", pol_refused(lambda: wr(laf, "flowclas_official_sam", kg2)))
        chk("confirm_distinct_config_new_tag_ok", not pol_refused(lambda: wr(laf, "flowclas_official_sam_pps32", kg2)))
        wu = wr(laf, "unfinalized", kg1)
        wu.write_frame("img_001", {"score": s})  # crash before finalize: frames of an unknown config
        chk("confirm_unfinalized_slot_refused", pol_refused(lambda: wr(laf, "unfinalized", kg2)))
        we = wr("DEV-test", "t0", kg2)  # EXPLORE slot t0 holds k1: purged, replacement recorded
        chk("explore_slot_purged", we.replaced_cache_key == k1 and not any(we.dir.glob("*.npz"))
            and not (we.dir / "cache_meta.json").exists() and we.meta.get("replaced_cache_key") == k1)

    for name, ok in _audit72_checks().items():
        chk(name, ok)
    print(json.dumps({"self_test": "PASS", "passed": len(checks), "total": len(checks)}, indent=2))
    return 0


def _audit72_checks() -> dict[str, bool]:
    """Audit #72 corr. 1 + 3 (synthetic, temp dir only): frames.jsonl hashed and parsed from the same bytes; the
    auditor's 60-ids / 59-npz sidecar (originals' npz hashes kept) refused; record uniqueness / n_frames; symlinked
    npz / sidecar / meta / slot refused; FIFO refused without blocking; a hardlinked npz (sim pattern) accepted."""
    c: dict[str, bool] = {}
    g = "c" * 40

    def refused(fn: Any, expect: str) -> bool:
        try:
            fn()
        except CachePolicyError as exc:
            if expect not in str(exc):
                print(f"[cache_io] refused for another reason (want {expect!r}): {exc}", file=sys.stderr)
            return expect in str(exc)
        return False

    with tempfile.TemporaryDirectory(prefix="roadobs_a72_") as td:
        root = Path(td) / "cache"
        w = ScoreCacheWriter(split="DEV-test", tag="a72", cache_key="k" * 64, manifest_path="manifests/dev.json",
                             meta={}, git_sha=g, git_dirty=False, cache_root=root, min_free_gib=0.1)
        n = 60
        for i in range(n):
            w.write_frame(f"seq/f{i:02d}", {"score": np.full((4, 4), i, np.float32)})
        w.finalize()
        d = w.dir
        good_side = (d / "frames.jsonl").read_bytes()
        good_meta = (d / "cache_meta.json").read_bytes()
        recs = [json.loads(ln) for ln in good_side.decode().splitlines()]
        meta0, by0 = load_cache_meta(d)
        c["a72/control_60_frames"] = len(by0) == n and list(by0) == [r["image_id"] for r in recs]
        c["a72/writer_name_binding"] = all(r["file"] == npz_name_for(r["image_id"]) for r in recs)

        def put(lines: list[dict[str, Any]], **meta_upd: Any) -> None:
            body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in lines).encode()
            (d / "frames.jsonl").write_bytes(body)
            m = json.loads(good_meta)
            m["frames_jsonl_sha256"] = hashlib.sha256(body).hexdigest()  # self-consistent attacker (unpinned read)
            m.update(meta_upd)
            (d / "cache_meta.json").write_bytes(json.dumps(m, indent=2, sort_keys=True).encode())

        def restore() -> None:
            (d / "frames.jsonl").write_bytes(good_side)
            (d / "cache_meta.json").write_bytes(good_meta)

        # the auditor's case: 60 ids, record 59 points at record 58's npz with record 58's original sha256
        dup = [dict(r) for r in recs]
        dup[59] = {**dup[59], "file": recs[58]["file"], "sha256": recs[58]["sha256"], "size_bytes": recs[58]["size_bytes"]}
        put(dup)
        c["a72/60_ids_59_npz_refused"] = refused(lambda: load_cache_meta(d), "record -> npz binding refused")
        # same with the npz bytes copied under the right name (binding ok, duplicated bytes)
        (d / recs[59]["file"]).rename(d / "spare.npz")
        (d / recs[59]["file"]).write_bytes((d / recs[58]["file"]).read_bytes())
        dup2 = [dict(r) for r in recs]
        dup2[59] = {**dup2[59], "sha256": recs[58]["sha256"], "size_bytes": recs[58]["size_bytes"]}
        put(dup2, total_bytes=sum(r["size_bytes"] for r in dup2))
        c["a72/duplicated_npz_bytes_refused"] = refused(lambda: load_cache_meta(d), "shared by two records")
        (d / recs[59]["file"]).unlink()
        (d / "spare.npz").rename(d / recs[59]["file"])
        put(recs + [recs[0]], n_frames=n + 1)
        c["a72/duplicate_image_id_refused"] = refused(lambda: load_cache_meta(d), "duplicate image_id")
        put(recs[:-1])
        c["a72/n_frames_mismatch_refused"] = refused(lambda: load_cache_meta(d), "!= cache_meta n_frames")
        put(recs, total_bytes=1)
        c["a72/total_bytes_mismatch_refused"] = refused(lambda: load_cache_meta(d), "total_bytes")
        put([{k: v for k, v in r.items() if k != "sha256"} if i == 3 else r for i, r in enumerate(recs)])
        c["a72/missing_sha_refused"] = refused(lambda: load_cache_meta(d), "is not 64 hex")
        restore()

        # race: frames.jsonl rewritten (to the 60-ids / 59-npz body + matching meta) right after the single read
        bad_body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in dup).encode()
        reads: list[str] = []
        orig_rrb = globals()["read_regular_bytes"]
        orig_open, orig_rb, orig_rt = open, Path.read_bytes, Path.read_text
        import builtins

        def _rrb(path: Path, what: str = "cache file") -> bytes:
            data = orig_rrb(path, what)
            reads.append(Path(path).name)
            if Path(path).name == "frames.jsonl":
                (d / "frames.jsonl").write_bytes(bad_body)
                m = json.loads(good_meta)
                m["frames_jsonl_sha256"] = hashlib.sha256(bad_body).hexdigest()
                (d / "cache_meta.json").write_bytes(json.dumps(m).encode())
            return data

        def _bop(file: Any, *a: Any, **k: Any) -> Any:
            if isinstance(file, (str, Path)) and Path(file).name == "frames.jsonl":
                reads.append("builtins.open")
            return orig_open(file, *a, **k)

        def _prb(self: Path) -> bytes:
            if self.name == "frames.jsonl":
                reads.append("Path.read_bytes")
            return orig_rb(self)

        def _prt(self: Path, *a: Any, **k: Any) -> str:
            if self.name == "frames.jsonl":
                reads.append("Path.read_text")
            return orig_rt(self, *a, **k)
        globals()["read_regular_bytes"] = _rrb
        builtins.open, Path.read_bytes, Path.read_text = _bop, _prb, _prt  # type: ignore[method-assign]
        try:
            _, by_r = load_cache_meta(d)
        finally:
            globals()["read_regular_bytes"] = orig_rrb
            builtins.open, Path.read_bytes, Path.read_text = orig_open, orig_rb, orig_rt  # type: ignore[method-assign]
        c["a72/race_parsed_bytes_are_hashed_bytes"] = (by_r == by0 and by_r[recs[59]["image_id"]]["file"]
                                                       == recs[59]["file"])
        c["a72/race_single_sidecar_read"] = reads == ["cache_meta.json", "frames.jsonl"]
        c["a72/race_rewritten_refused_next_load"] = refused(lambda: load_cache_meta(d), "record -> npz binding")
        restore()

        # symlinks: npz / frames.jsonl / cache_meta.json / slot directory
        outside = Path(td) / "outside"
        outside.mkdir()
        tgt = d / recs[5]["file"]
        ext = outside / tgt.name
        ext.write_bytes(tgt.read_bytes())  # same bytes outside the slot: SHA would match, the symlink must not
        tgt.unlink()
        tgt.symlink_to(ext)
        c["a72/symlink_npz_refused_meta"] = refused(lambda: load_cache_meta(d), "is a symlink")
        c["a72/symlink_npz_refused_read"] = refused(lambda: read_cached_frame(d, recs[5]), "is a symlink")
        c["a72/symlink_npz_refused_read_noverify"] = refused(lambda: read_cached_frame(d, recs[5], verify_sha=False),
                                                             "is a symlink")
        c["a72/symlink_npz_refused_at_open"] = refused(lambda: read_regular_bytes(tgt), "is a symlink")
        tgt.unlink()
        os.link(ext, tgt)  # the sims' pattern: a hardlink is a regular file, same inode
        c["a72/hardlink_npz_accepted"] = (read_cached_frame(d, recs[5])["score"][0, 0] == 5
                                          and len(load_cache_meta(d)[1]) == n)
        for fname in ("frames.jsonl", "cache_meta.json"):
            real = d / fname
            moved = outside / fname
            real.rename(moved)
            real.symlink_to(moved)
            c[f"a72/symlink_{fname}_refused"] = refused(lambda: load_cache_meta(d), "is a symlink")
            real.unlink()
            moved.rename(real)
        lnk = d.parent / "a72_link"
        lnk.symlink_to(d, target_is_directory=True)
        c["a72/symlink_slot_dir_refused"] = refused(lambda: load_cache_meta(lnk), "is a symlink")
        fifo = outside / "f.npz"
        os.mkfifo(fifo)
        c["a72/fifo_refused_without_blocking"] = refused(lambda: read_regular_bytes(fifo), "not a regular file")
        c["a72/control_after_restore"] = len(load_cache_meta(d)[1]) == n
    return c


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
