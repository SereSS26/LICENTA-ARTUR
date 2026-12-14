#!/usr/bin/env python3
"""SHA-256 generator / verifier for the immutable trees ``eval/`` and ``manifests/``.

Anti-reward-hacking guard (AGENTS.md §3.1). Stdlib only, so it also runs as a git hook
or from ``scripts/gpu_queue_runner.py`` without the project venv.

Subcommands
-----------
  generate   write ``manifests/immutable_hashes.json`` (first freeze, G0).
             Overwriting an existing file requires ``--force --decision DEC-xxx``
             (the change must be approved by both agents and logged in coord/DECISIONS.md).
  verify     recompute and compare; exit 1 on any added / removed / modified file.
  digest     print the tree digest of one root (``eval`` or ``manifests``); this is the
             ``eval_sha`` logged to Forge by ``roadobs.tracking``.

Tree digest algorithm (stable, documented, do not change without a DECISIONS entry):
  sha256( b"".join(f"{relpath}\\0{file_sha256}\\n" for relpath in sorted(posix relpaths)) )
  relpaths are relative to the workspace root (e.g. ``eval/smiyc_wrapper.py``).
  Symlinks are not followed: their entry is sha256(b"symlink:" + target).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import getpass
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Final

WORKSPACE_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
IMMUTABLE_ROOTS: Final[tuple[str, ...]] = ("eval", "manifests")
HASHES_RELPATH: Final[str] = "manifests/immutable_hashes.json"
SCHEMA_VERSION: Final[int] = 1

_EXCLUDED_DIR_NAMES: Final[frozenset[str]] = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
_EXCLUDED_FILE_SUFFIXES: Final[tuple[str, ...]] = (".pyc", ".pyo", ".swp", ".tmp")
_EXCLUDED_FILE_NAMES: Final[frozenset[str]] = frozenset({".DS_Store"})
_CHUNK: Final[int] = 1 << 20


def sha256_file(path: Path) -> str:
    """Streaming SHA-256 of a regular file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _entry_sha(path: Path) -> str:
    if path.is_symlink():
        return hashlib.sha256(b"symlink:" + os.readlink(path).encode()).hexdigest()
    return sha256_file(path)


def _is_excluded(rel: str, name: str) -> bool:
    return (
        rel == HASHES_RELPATH  # the hash file cannot hash itself
        or name in _EXCLUDED_FILE_NAMES
        or name.endswith(_EXCLUDED_FILE_SUFFIXES)
    )


def hash_tree(root_name: str, workspace: Path = WORKSPACE_ROOT) -> dict[str, str]:
    """Return ``{relpath: sha256}`` for every file under ``workspace/root_name`` (sorted)."""
    if root_name not in IMMUTABLE_ROOTS:
        raise ValueError(f"unknown immutable root {root_name!r}; expected one of {IMMUTABLE_ROOTS}")
    base = workspace / root_name
    if not base.is_dir():
        raise FileNotFoundError(f"immutable root missing: {base}")
    files: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _EXCLUDED_DIR_NAMES)
        for name in sorted(filenames):
            p = Path(dirpath) / name
            rel = p.relative_to(workspace).as_posix()
            if _is_excluded(rel, name):
                continue
            files[rel] = _entry_sha(p)
    return dict(sorted(files.items()))


def tree_digest(files: dict[str, str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(f"{rel}\0{files[rel]}\n".encode())
    return h.hexdigest()


def digest_root(root_name: str, workspace: Path = WORKSPACE_ROOT) -> str:
    """Tree digest of one immutable root (``eval_sha`` when ``root_name == 'eval'``)."""
    return tree_digest(hash_tree(root_name, workspace))


def build_record(workspace: Path, decision: str | None) -> dict[str, object]:
    roots: dict[str, object] = {}
    for name in IMMUTABLE_ROOTS:
        files = hash_tree(name, workspace)
        roots[name] = {"tree_sha256": tree_digest(files), "n_files": len(files), "files": files}
    return {
        "schema": SCHEMA_VERSION,
        "algorithm": "sha256",
        "generated_at_utc": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_by": getpass.getuser(),
        "decision": decision,
        "roots": roots,
    }


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def cmd_generate(workspace: Path, force: bool, decision: str | None) -> int:
    out = workspace / HASHES_RELPATH
    if out.exists() and not force:
        print(f"[verify_hashes] REFUSED: {HASHES_RELPATH} already exists (frozen). "
              "Re-freezing needs --force --decision DEC-xxx (approval of BOTH agents).", file=sys.stderr)
        return 2
    if out.exists() and force and not (decision and decision.startswith("DEC-")):
        print("[verify_hashes] REFUSED: --force requires --decision DEC-xxx referencing coord/DECISIONS.md.",
              file=sys.stderr)
        return 2
    record = build_record(workspace, decision)
    _write_json_atomic(out, record)
    roots = record["roots"]
    assert isinstance(roots, dict)
    for name, info in roots.items():
        print(f"[verify_hashes] {name}: {info['n_files']} files, tree_sha256={info['tree_sha256']}")
    print(f"[verify_hashes] wrote {out}")
    return 0


def verify(workspace: Path = WORKSPACE_ROOT) -> tuple[bool, list[str]]:
    """Return ``(ok, problems)``. Missing hash file => ``(False, [...])``."""
    path = workspace / HASHES_RELPATH
    if not path.is_file():
        return False, [f"missing {HASHES_RELPATH} (run `generate` at the G0 freeze)"]
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA_VERSION or record.get("algorithm") != "sha256":
        return False, [f"unsupported schema/algorithm in {HASHES_RELPATH}"]
    problems: list[str] = []
    for name in IMMUTABLE_ROOTS:
        expected: dict[str, str] = record["roots"][name]["files"]
        actual = hash_tree(name, workspace)
        for rel in sorted(expected.keys() - actual.keys()):
            problems.append(f"REMOVED  {rel}")
        for rel in sorted(actual.keys() - expected.keys()):
            problems.append(f"ADDED    {rel}")
        for rel in sorted(expected.keys() & actual.keys()):
            if expected[rel] != actual[rel]:
                problems.append(f"MODIFIED {rel}")
        if tree_digest(expected) != record["roots"][name]["tree_sha256"]:
            problems.append(f"CORRUPT  {HASHES_RELPATH}: stored tree digest for {name} is inconsistent")
    return not problems, problems


def cmd_verify(workspace: Path) -> int:
    ok, problems = verify(workspace)
    for p in problems:
        print(f"[verify_hashes] {p}", file=sys.stderr)
    if ok:
        for name in IMMUTABLE_ROOTS:
            print(f"[verify_hashes] OK {name} tree_sha256={digest_root(name, workspace)}")
        return 0
    print("[verify_hashes] FAILED: immutable trees differ from the frozen record.", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", type=Path, default=WORKSPACE_ROOT, help="workspace root (default: repo root)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="freeze eval/ + manifests/ into manifests/immutable_hashes.json")
    g.add_argument("--force", action="store_true", help="overwrite an existing frozen record")
    g.add_argument("--decision", default=None, help="DEC-xxx id approving the re-freeze (required with --force)")
    sub.add_parser("verify", help="verify eval/ + manifests/ against the frozen record")
    d = sub.add_parser("digest", help="print the tree digest of one root")
    d.add_argument("root", choices=IMMUTABLE_ROOTS)
    args = ap.parse_args(argv)
    ws: Path = args.workspace.resolve()

    if args.cmd == "generate":
        return cmd_generate(ws, args.force, args.decision)
    if args.cmd == "verify":
        return cmd_verify(ws)
    print(digest_root(args.root, ws))
    return 0


if __name__ == "__main__":
    sys.exit(main())
