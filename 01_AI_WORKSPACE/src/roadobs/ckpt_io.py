"""Hash-verified, allowlist-restricted inspection of (Lightning) checkpoints.

Why: UEM checkpoints pickle ``easydict.EasyDict`` hparams, which torch>=2.6's
``weights_only=True`` unpickler rejects (SETITEM on a dict subclass), while
Lightning 2.5 ``load_from_checkpoint`` calls ``torch.load(weights_only=False)``
(full pickle => arbitrary code execution). Before any full load we therefore

1. verify the file's SHA-256 against a pinned value, and
2. unpickle it with a restricted ``find_class`` that only resolves an explicit
   allowlist of globals. Anything else resolves to an inert stub that records
   the reference and swallows its arguments (``mode="audit"``) or raises
   (``mode="strict"``). No non-allowlisted callable is ever executed.

A checkpoint that passes ``strict`` contains only allowlisted globals, so the
subsequent full ``torch.load`` inside Lightning cannot execute foreign code.

Pure CPU; never touches CUDA (``map_location="cpu"``, ``mmap=True``).
"""

from __future__ import annotations

import hashlib
import pickle
import types
from pathlib import Path
from typing import Any, Final

# (module, qualname) pairs the restricted unpickler may resolve to real objects.
# Storage classes (torch.*Storage) are resolved by torch's own UnpicklerWrapper
# before reaching ``find_class`` and never get here.
ALLOWED_GLOBALS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("collections", "OrderedDict"),
        ("collections", "defaultdict"),
        ("builtins", "set"),
        ("builtins", "frozenset"),
        ("builtins", "slice"),
        ("easydict", "EasyDict"),
        ("torch", "Size"),
        ("torch", "device"),
        ("torch", "float32"),
        ("torch", "float16"),
        ("torch", "bfloat16"),
        ("torch", "int64"),
        ("torch", "Tensor"),
        # (func, new_type, args, state): func/new_type are themselves resolved through
        # find_class, so this stays gated by the allowlist (also in torch's weights_only set).
        ("torch._tensor", "_rebuild_from_type_v2"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch._utils", "_rebuild_parameter"),
        ("torch._utils", "_rebuild_parameter_with_state"),
        ("torch.serialization", "_get_layout"),
        ("torch", "strided"),
    }
)


class DisallowedGlobal(pickle.UnpicklingError):
    pass


def sha256_file(path: str | Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _make_pickle_module(mode: str, seen: set[tuple[str, str]], stubbed: set[tuple[str, str]]):
    if mode not in ("audit", "strict"):
        raise ValueError(mode)

    class _Stub:
        """Inert placeholder for a non-allowlisted global (audit mode only)."""

        _ref: tuple[str, str] = ("?", "?")

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __setstate__(self, state: Any) -> None:
            self._state_type = type(state).__name__

        def __repr__(self) -> str:
            return f"<stub {self._ref[0]}.{self._ref[1]}>"

    class RestrictedUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):  # noqa: D401
            ref = (module, name)
            seen.add(ref)
            if ref in ALLOWED_GLOBALS:
                return super().find_class(module, name)
            if mode == "strict":
                raise DisallowedGlobal(f"non-allowlisted global {module}.{name}")
            stubbed.add(ref)
            return type(f"Stub_{module}_{name}".replace(".", "_"), (_Stub,), {"_ref": ref})

    def _refuse_legacy_load(*_args: Any, **_kwargs: Any) -> Any:
        # torch only calls ``pickle_module.load`` on the legacy (pre-1.6, non-zip) path, which
        # would bypass ``RestrictedUnpickler``. Refuse it explicitly (audit iter #4 §4) instead of
        # relying on ``mmap=True`` rejecting non-zip files.
        raise DisallowedGlobal("legacy (non-zip) checkpoint format refused by restricted loader")

    mod = types.ModuleType("roadobs_restricted_pickle")
    mod.Unpickler = RestrictedUnpickler  # type: ignore[attr-defined]
    mod.load = _refuse_legacy_load  # type: ignore[attr-defined]
    mod.__name__ = "roadobs_restricted_pickle"
    return mod


def restricted_load(path: str | Path, expected_sha256: str | None, mode: str = "strict") -> tuple[dict, dict]:
    """Load ``path`` on CPU via the restricted unpickler.

    Returns ``(checkpoint, report)``. ``report`` lists every global referenced
    and every stubbed (non-allowlisted) one. Raises if the hash mismatches or,
    in ``strict`` mode, on the first non-allowlisted global.
    """
    import torch  # local import: keep module import torch-free

    path = Path(path)
    actual = sha256_file(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise RuntimeError(f"sha256 mismatch for {path.name}: {actual} != {expected_sha256}")
    seen: set[tuple[str, str]] = set()
    stubbed: set[tuple[str, str]] = set()
    pm = _make_pickle_module(mode, seen, stubbed)
    ckpt = torch.load(path, map_location="cpu", weights_only=False, pickle_module=pm, mmap=True)
    report = {
        "file": path.name,
        "sha256": actual,
        "sha256_expected": expected_sha256,
        "mode": mode,
        "globals_seen": sorted(".".join(r) for r in seen),
        "globals_stubbed": sorted(".".join(r) for r in stubbed),
    }
    return ckpt, report


def state_dict_summary(sd: dict) -> dict:
    """Per top-2-level-prefix tensor counts / numel, plus dtypes (no values)."""
    groups: dict[str, list[int]] = {}
    dtypes: set[str] = set()
    for k, v in sd.items():
        p = ".".join(k.split(".")[:2])
        g = groups.setdefault(p, [0, 0])
        g[0] += 1
        g[1] += int(v.numel())
        dtypes.add(str(v.dtype))
    return {
        "n_tensors": len(sd),
        "numel_total": sum(g[1] for g in groups.values()),
        "dtypes": sorted(dtypes),
        "prefixes": {p: {"n": n, "numel": m} for p, (n, m) in sorted(groups.items())},
    }
