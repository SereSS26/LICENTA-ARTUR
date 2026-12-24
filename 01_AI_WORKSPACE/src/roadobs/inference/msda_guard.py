"""Runtime guard for UEM's pixel-decoder MSDeformAttn kernel (audit #57 obs. 2; no edits to ``third_party/``).

Upstream ``modeling/modules/pixel_decoder/ops/modules/ms_deform_attn.py:116-121`` wraps the CUDA
``MSDeformAttnFunction`` in a bare ``try/except`` that silently falls back to the pure-PyTorch
``ms_deform_attn_core_pytorch`` (``F.grid_sample``) whenever the CUDA kernel refuses its input. Under
``torch.autocast(bfloat16)`` ``value`` becomes bf16 and the kernel dispatches only float/double
(``ms_deform_attn_cuda.cu:69``), so the iter-#57 bf16 runs swapped kernels without any message: their latency / VRAM
are *not* a clean bf16 effect.

``install(mode)`` re-binds names inside the already-imported upstream modules (process-local, files untouched):

* ``"count"`` - upstream numerics unchanged (CUDA first, silent fallback kept) but every CUDA call and every
  PyTorch fallback is counted -> logged as ``msda_cuda_calls`` / ``msda_fallback_calls``.
* ``"fp32"``  - ``MSDeformAttn.forward`` runs with autocast disabled on fp32 inputs, so the CUDA kernel always gets
  fp32; any fallback raises ``MSDAFallbackError`` (the bf16 "fast mode" keeps only the DINOv2 backbone + heads in bf16).
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Mode = Literal["count", "fp32"]


class MSDAFallbackError(RuntimeError):
    """The PyTorch grid_sample fallback was reached while the guard forbids it."""


@dataclass
class MSDAStats:
    mode: str = "none"
    n_modules_patched: int = 0
    cuda_calls: int = 0
    fallback_calls: int = 0
    cuda_value_dtypes: list[str] = field(default_factory=list)
    fallback_value_dtypes: list[str] = field(default_factory=list)
    # iter #59: instances of the upstream MSDeformAttn class inside the *live* model (-1 = model not given).
    # UEM D-D is DINOv2 + linear seg/OoD heads (d_d.ckpt: 267 tensors, 0 `sampling_offsets`), so this is 0 there:
    # the module is imported by `modeling/modules/maskformer.py` but never instantiated -> zero calls is correct.
    n_in_model: int = -1

    def as_metrics(self) -> dict[str, float]:
        return {"msda_cuda_calls": float(self.cuda_calls), "msda_fallback_calls": float(self.fallback_calls),
                "msda_mode_fp32": float(self.mode == "fp32"), "msda_in_model": float(self.n_in_model)}

    def check_bound(self) -> None:
        """After inference: a model that contains MSDeformAttn must have routed calls through the guard; a model
        without it must have none (iter-#58 jobs raised here on D-D, which has no MSDeformAttn at all)."""
        calls = self.cuda_calls + self.fallback_calls
        if self.n_in_model < 0:
            raise RuntimeError("msda_guard: install(..., model=...) not given; cannot tell absent from unbound")
        if self.n_in_model > 0 and calls == 0:
            raise RuntimeError(f"msda_guard: {self.n_in_model} MSDeformAttn modules in the model but no call seen")
        if self.n_in_model == 0 and calls > 0:
            raise RuntimeError(f"msda_guard: {calls} MSDeformAttn calls but none in the model")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


STATS = MSDAStats()
_PATCHED: set[int] = set()


def _upstream_modules() -> list[Any]:
    return [m for name, m in list(sys.modules.items())
            if m is not None and name.endswith("ms_deform_attn") and hasattr(m, "MSDeformAttn")
            and hasattr(m, "MSDeformAttnFunction") and hasattr(m, "ms_deform_attn_core_pytorch")]


def install(mode: Mode, model: Any = None) -> MSDAStats:
    """Patch every imported upstream ``ms_deform_attn`` module once. Call after the UEM model is built; pass the
    live ``model`` so the guard records how many MSDeformAttn instances it actually contains."""
    import torch

    if mode not in ("count", "fp32"):
        raise ValueError(f"msda guard mode {mode!r}")
    all_mods = _upstream_modules()
    mods = [m for m in all_mods if id(m) not in _PATCHED]
    if not mods and not _PATCHED:
        raise RuntimeError("msda_guard: upstream ms_deform_attn module not imported (load the UEM runner first)")
    STATS.mode = mode
    if model is not None:
        classes = tuple(m.MSDeformAttn for m in all_mods)
        STATS.n_in_model = sum(1 for sub in model.modules() if isinstance(sub, classes))
    for m in mods:
        orig_fn, orig_core, orig_forward = m.MSDeformAttnFunction, m.ms_deform_attn_core_pytorch, m.MSDeformAttn.forward

        class _CountingFunction:
            @staticmethod
            def apply(value: Any, *rest: Any) -> Any:
                out = orig_fn.apply(value, *rest)  # raises on bf16 -> upstream except -> _core below
                STATS.cuda_calls += 1
                d = str(value.dtype)
                if d not in STATS.cuda_value_dtypes:
                    STATS.cuda_value_dtypes.append(d)
                return out

        def _core(value: Any, *rest: Any, _orig: Any = orig_core) -> Any:
            STATS.fallback_calls += 1
            d = str(value.dtype)
            if d not in STATS.fallback_value_dtypes:
                STATS.fallback_value_dtypes.append(d)
            if STATS.mode == "fp32":
                raise MSDAFallbackError(f"MSDeformAttn PyTorch fallback reached in fp32 guard mode (value {d})")
            return _orig(value, *rest)

        def _forward_fp32(self: Any, *args: Any, _orig: Any = orig_forward, **kwargs: Any) -> Any:
            if STATS.mode != "fp32" or not torch.is_autocast_enabled("cuda"):
                return _orig(self, *args, **kwargs)
            cast = lambda t: t.float() if torch.is_tensor(t) and t.is_floating_point() else t  # noqa: E731
            with torch.autocast("cuda", enabled=False):
                return _orig(self, *[cast(a) for a in args], **{k: cast(v) for k, v in kwargs.items()})

        m.MSDeformAttnFunction = _CountingFunction
        m.ms_deform_attn_core_pytorch = _core
        m.MSDeformAttn.forward = _forward_fp32
        _PATCHED.add(id(m))
        STATS.n_modules_patched += 1
    return STATS


def reset_counts() -> None:
    STATS.cuda_calls = STATS.fallback_calls = 0
    STATS.cuda_value_dtypes.clear()
    STATS.fallback_value_dtypes.clear()


def _self_test() -> int:
    """CPU-only: a fake upstream module reproducing the bare try/except (no CUDA context is ever created)."""
    import json
    import types

    import torch

    src = '''
import torch
class MSDeformAttnFunction:
    @staticmethod
    def apply(value, *rest):
        if value.dtype not in (torch.float32, torch.float64):
            raise RuntimeError("ms_deform_attn_forward_cuda not implemented for BFloat16")
        return value * 2
def ms_deform_attn_core_pytorch(value, *rest):
    return value * 2
class MSDeformAttn(torch.nn.Module):
    def forward(self, value):
        try:
            return MSDeformAttnFunction.apply(value, None)
        except:  # noqa: E722  (upstream style)
            return ms_deform_attn_core_pytorch(value, None)
'''
    fake = types.ModuleType("fake_pkg.ops.modules.ms_deform_attn")
    exec(compile(src, "<fake_msda>", "exec"), fake.__dict__)  # noqa: S102 - test fixture only
    sys.modules[fake.__name__] = fake
    try:
        m = fake.MSDeformAttn()
        with_msda = torch.nn.Sequential(torch.nn.Linear(2, 2), m)
        st = install("count", model=with_msda)
        n_with = st.n_in_model
        out32 = m.forward(torch.ones(3))
        out16 = m.forward(torch.ones(3, dtype=torch.bfloat16))
        checks = {
            "patched_one_module": st.n_modules_patched == 1,
            "counts_instances_in_model": n_with == 1,
            "fp32_uses_cuda_path": st.cuda_calls == 1 and torch.equal(out32, torch.full((3,), 2.0)),
            "bf16_fallback_counted": st.fallback_calls == 1 and st.fallback_value_dtypes == ["torch.bfloat16"],
            "numerics_unchanged": torch.equal(out16.float(), torch.full((3,), 2.0)),
        }
        reset_counts()
        install("fp32")  # already patched: switches mode only
        raised = False
        try:
            m.forward(torch.ones(3, dtype=torch.bfloat16))  # CPU: no CUDA autocast -> kernel refuses -> must raise
        except MSDAFallbackError:
            raised = True
        checks["fp32_mode_forbids_fallback"] = raised and STATS.fallback_calls == 1
        checks["fp32_mode_cuda_path_ok"] = torch.equal(m.forward(torch.ones(2)), torch.full((2,), 2.0))
        # iter #59: UEM D-D has no MSDeformAttn -> zero calls must pass; a model with it but zero calls must fail
        reset_counts()
        install("count", model=torch.nn.Sequential(torch.nn.Linear(2, 2)))
        STATS.check_bound()
        checks["absent_zero_calls_ok"] = STATS.n_in_model == 0 and STATS.as_metrics()["msda_in_model"] == 0.0
        STATS.n_in_model = 1
        try:
            STATS.check_bound()
            checks["present_zero_calls_refused"] = False
        except RuntimeError:
            checks["present_zero_calls_refused"] = True
        STATS.n_in_model = 0
        m.forward(torch.ones(2))
        try:
            STATS.check_bound()
            checks["absent_but_called_refused"] = False
        except RuntimeError:
            checks["absent_but_called_refused"] = True
        STATS.n_in_model = -1
        try:
            STATS.check_bound()
            checks["unknown_model_refused"] = False
        except RuntimeError:
            checks["unknown_model_refused"] = True
    finally:
        sys.modules.pop(fake.__name__, None)
    ok = all(checks.values())
    print(json.dumps({"msda_guard_self_test": "PASS" if ok else "FAIL", **checks}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_self_test() if "--self-test" in sys.argv else 2)
