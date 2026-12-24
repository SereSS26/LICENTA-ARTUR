"""Synchronised GPU latency + VRAM profiling (AGENTS.md §1.3 protocol).

Protocol implemented here
-------------------------
* every timed call is bracketed by ``torch.cuda.synchronize()`` (wall clock, so CPU-side
  work such as window selection / fusion is included — the method's latency must include
  τ estimation, VoI selection and fusion);
* ``n_warmup = 30`` untimed frames, ``n_frames >= 200`` timed frames;
* baseline (A) and candidate (B) are interleaved per frame (``ABAB``; ``ABBA`` optional to
  counterbalance order effects), repeated ``n_repeats = 5`` times; the reported p50 / p95
  are medians over repeats; latency is reported **relative to the baseline on the same vGPU**;
* VRAM: peak allocated / reserved per method (peak stats reset before each call, outside
  the timed region) checked against the safe budget of 14.0 GiB on the H200-17C vGPU;
* GFLOPs via ``torch.utils.flop_counter`` (custom CUDA ops such as MSDeformAttn are NOT counted).

Everything also runs on CPU (synchronise becomes a no-op) so it can be self-tested without
touching the GPU. Real GPU profiling must go through ``scripts/gpu_queue_runner.py``.

CLI::

    PYTHONPATH=src python -m roadobs.profiling selftest          # CPU only
    PYTHONPATH=src python -m roadobs.profiling jitter --device cuda   # via the GPU queue only!
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Final, Literal

import numpy as np
import torch

GIB: Final[float] = float(1 << 30)
SAFE_VRAM_GIB: Final[float] = 14.0
DEFAULT_WARMUP: Final[int] = 30
DEFAULT_FRAMES: Final[int] = 200
DEFAULT_REPEATS: Final[int] = 5
JITTER_ABAB_MANDATORY: Final[float] = 1.3  # p95/p50 above this => time-sliced vGPU suspected
ENV_MEM_FRACTION: Final[str] = "ROADOBS_CUDA_MEM_FRACTION"  # set by the queue runner for P2 jobs


# --------------------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class LatencyStats:
    n: int
    p50_ms: float
    p95_ms: float
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float

    @classmethod
    def from_samples(cls, samples_ms: Sequence[float]) -> LatencyStats:
        if len(samples_ms) == 0:
            raise ValueError("no latency samples")
        a = np.asarray(samples_ms, dtype=np.float64)
        if not np.isfinite(a).all():
            raise ValueError("non-finite latency sample")
        return cls(n=int(a.size), p50_ms=float(np.percentile(a, 50)), p95_ms=float(np.percentile(a, 95)),
                   mean_ms=float(a.mean()), std_ms=float(a.std(ddof=1)) if a.size > 1 else 0.0,
                   min_ms=float(a.min()), max_ms=float(a.max()))

    @property
    def jitter(self) -> float:
        return self.p95_ms / self.p50_ms if self.p50_ms > 0 else float("inf")


@dataclass(slots=True)
class VramStats:
    peak_alloc_bytes: int = 0
    peak_reserved_bytes: int = 0
    total_bytes: int = 0
    budget_gib: float = SAFE_VRAM_GIB

    @property
    def peak_alloc_gib(self) -> float:
        return self.peak_alloc_bytes / GIB

    @property
    def peak_reserved_gib(self) -> float:
        return self.peak_reserved_bytes / GIB

    @property
    def within_budget(self) -> bool:
        return self.peak_reserved_gib <= self.budget_gib

    def merge(self, other: VramStats) -> None:
        self.peak_alloc_bytes = max(self.peak_alloc_bytes, other.peak_alloc_bytes)
        self.peak_reserved_bytes = max(self.peak_reserved_bytes, other.peak_reserved_bytes)
        self.total_bytes = max(self.total_bytes, other.total_bytes)

    def summary(self, prefix: str = "") -> dict[str, float | bool]:
        return {f"{prefix}vram_peak_alloc_gib": self.peak_alloc_gib,
                f"{prefix}vram_peak_reserved_gib": self.peak_reserved_gib,
                f"{prefix}vram_within_budget": self.within_budget}


@dataclass(frozen=True, slots=True)
class SingleProfile:
    latency: LatencyStats
    vram: VramStats
    samples_ms: list[float] = field(repr=False)

    def summary(self, prefix: str = "") -> dict[str, float | bool]:
        return {f"{prefix}lat_p50_ms": self.latency.p50_ms, f"{prefix}lat_p95_ms": self.latency.p95_ms,
                f"{prefix}lat_mean_ms": self.latency.mean_ms, f"{prefix}lat_jitter": self.latency.jitter,
                **self.vram.summary(prefix)}


@dataclass(frozen=True, slots=True)
class ABABResult:
    a: LatencyStats                 # medians over repeats (n = frames per repeat)
    b: LatencyStats
    per_repeat_a: list[LatencyStats]
    per_repeat_b: list[LatencyStats]
    vram_a: VramStats
    vram_b: VramStats
    paired_diff_p50_ms: float       # median over frames of (B - A), pooled over repeats
    order: str
    # raw timed samples per repeat, frame order (V-01c-2b-3: the analyzer recomputes the percentiles from them)
    samples_a_ms: list[list[float]] = field(default_factory=list, repr=False)
    samples_b_ms: list[list[float]] = field(default_factory=list, repr=False)

    @property
    def ratio_p50(self) -> float:
        return self.b.p50_ms / self.a.p50_ms

    @property
    def ratio_p95(self) -> float:
        return self.b.p95_ms / self.a.p95_ms

    @property
    def abab_mandatory(self) -> bool:
        return max(self.a.jitter, self.b.jitter) > JITTER_ABAB_MANDATORY

    def summary(self) -> dict[str, float | bool]:
        """Forge keys: ``lat_*`` / ``vram_*`` describe the candidate (B); ``baseline_*`` describe A."""
        return {
            "lat_p50_ms": self.b.p50_ms, "lat_p95_ms": self.b.p95_ms,
            "baseline_lat_p50_ms": self.a.p50_ms, "baseline_lat_p95_ms": self.a.p95_ms,
            "lat_ratio_p50": self.ratio_p50, "lat_ratio_p95": self.ratio_p95,
            "lat_paired_diff_p50_ms": self.paired_diff_p50_ms,
            "lat_jitter_max": max(self.a.jitter, self.b.jitter), "abab_mandatory": self.abab_mandatory,
            **self.vram_b.summary(), **self.vram_a.summary("baseline_"),
        }


# --------------------------------------------------------------------------------------
# Device helpers
# --------------------------------------------------------------------------------------
def _device(device: str | torch.device) -> torch.device:
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return d


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def device_info(device: str | torch.device = "cuda") -> dict[str, Any]:
    d = _device(device)
    info: dict[str, Any] = {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "device": str(d)}
    if d.type == "cuda":
        p = torch.cuda.get_device_properties(d)
        info.update(gpu_name=p.name, gpu_total_gib=p.total_memory / GIB, capability=f"{p.major}.{p.minor}",
                    cudnn=torch.backends.cudnn.version(), safe_vram_gib=SAFE_VRAM_GIB)
    return info


def apply_vram_budget(device: str | torch.device = "cuda", budget_gib: float = SAFE_VRAM_GIB) -> float:
    """Cap this process to ``min(budget, $ROADOBS_CUDA_MEM_FRACTION)`` of the device memory.

    Makes an over-budget run fail with OOM inside *our* process (tagged ``oom`` in Forge)
    instead of starving ``gnome-remote-desktop-daemon``. Returns the fraction applied.
    """
    d = _device(device)
    if d.type != "cuda":
        return 1.0
    total = torch.cuda.get_device_properties(d).total_memory
    fraction = min(1.0, budget_gib * GIB / total)
    env = os.environ.get(ENV_MEM_FRACTION)
    if env:
        fraction = min(fraction, float(env))
    torch.cuda.set_per_process_memory_fraction(fraction, d)
    return fraction


@contextlib.contextmanager
def track_vram(device: str | torch.device = "cuda", budget_gib: float = SAFE_VRAM_GIB) -> Iterator[VramStats]:
    """Reset CUDA peak stats on entry; fill the yielded ``VramStats`` on exit."""
    d = _device(device)
    stats = VramStats(budget_gib=budget_gib)
    if d.type == "cuda":
        synchronize(d)
        torch.cuda.reset_peak_memory_stats(d)
    try:
        yield stats
    finally:
        if d.type == "cuda":
            synchronize(d)
            stats.peak_alloc_bytes = int(torch.cuda.max_memory_allocated(d))
            stats.peak_reserved_bytes = int(torch.cuda.max_memory_reserved(d))
            stats.total_bytes = int(torch.cuda.get_device_properties(d).total_memory)


def count_gflops(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> float:
    """Forward GFLOPs of one call (aten ops with registered formulas only)."""
    from torch.utils.flop_counter import FlopCounterMode

    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        fn(*args, **kwargs)
    return counter.get_total_flops() / 1e9


# --------------------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------------------
def _timed_call(fn: Callable[[Any], Any], x: Any, device: torch.device, vram: VramStats | None) -> float:
    if vram is not None and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)  # outside the timed region
    synchronize(device)
    t0 = time.perf_counter_ns()
    out = fn(x)
    synchronize(device)
    t1 = time.perf_counter_ns()
    del out
    if vram is not None and device.type == "cuda":
        vram.merge(VramStats(peak_alloc_bytes=int(torch.cuda.max_memory_allocated(device)),
                             peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)),
                             total_bytes=int(torch.cuda.get_device_properties(device).total_memory)))
    return (t1 - t0) / 1e6


def _frame(inputs: Sequence[Any], i: int) -> Any:
    return inputs[i % len(inputs)]


def profile_single(
    fn: Callable[[Any], Any],
    inputs: Sequence[Any],
    *,
    device: str | torch.device = "cuda",
    n_warmup: int = DEFAULT_WARMUP,
    n_frames: int = DEFAULT_FRAMES,
    inference_mode: bool = True,
    budget_gib: float = SAFE_VRAM_GIB,
) -> SingleProfile:
    """Latency + VRAM of one method (G1 baseline runs; no A/B)."""
    if not inputs:
        raise ValueError("empty inputs")
    d = _device(device)
    vram = VramStats(budget_gib=budget_gib)
    ctx = torch.inference_mode() if inference_mode else contextlib.nullcontext()
    with ctx:
        for i in range(n_warmup):
            _timed_call(fn, _frame(inputs, i), d, None)
        samples = [_timed_call(fn, _frame(inputs, i), d, vram) for i in range(n_frames)]
    return SingleProfile(latency=LatencyStats.from_samples(samples), vram=vram, samples_ms=samples)


def abab_compare(
    fn_a: Callable[[Any], Any],
    fn_b: Callable[[Any], Any],
    inputs: Sequence[Any],
    *,
    device: str | torch.device = "cuda",
    n_warmup: int = DEFAULT_WARMUP,
    n_frames: int = DEFAULT_FRAMES,
    n_repeats: int = DEFAULT_REPEATS,
    order: Literal["ABAB", "ABBA"] = "ABAB",
    inference_mode: bool = True,
    budget_gib: float = SAFE_VRAM_GIB,
    progress: Callable[[int, int, float, float, bool], None] | None = None,
) -> ABABResult:
    """Interleaved A/B latency on identical frames. A = baseline (UEM D-D), B = candidate.

    ``progress(i, n, ta_ms, tb_ms, warmup)`` (optional, DEC-009 live telemetry) is called after every pair, outside
    the timed calls.
    """
    if not inputs:
        raise ValueError("empty inputs")
    if n_frames < 1 or n_repeats < 1:
        raise ValueError("n_frames and n_repeats must be >= 1")
    d = _device(device)
    vram_a, vram_b = VramStats(budget_gib=budget_gib), VramStats(budget_gib=budget_gib)
    per_a: list[LatencyStats] = []
    per_b: list[LatencyStats] = []
    raw_a: list[list[float]] = []
    raw_b: list[list[float]] = []
    diffs: list[float] = []
    ctx = torch.inference_mode() if inference_mode else contextlib.nullcontext()

    def pair(i: int, track: bool) -> tuple[float, float]:
        x = _frame(inputs, i)
        b_first = order == "ABBA" and i % 2 == 1
        if b_first:
            tb = _timed_call(fn_b, x, d, vram_b if track else None)
            ta = _timed_call(fn_a, x, d, vram_a if track else None)
        else:
            ta = _timed_call(fn_a, x, d, vram_a if track else None)
            tb = _timed_call(fn_b, x, d, vram_b if track else None)
        return ta, tb

    with ctx:
        for i in range(n_warmup):
            ta, tb = pair(i, track=False)
            if progress is not None:
                progress(i + 1, n_warmup, ta, tb, True)
        for _ in range(n_repeats):
            sa: list[float] = []
            sb: list[float] = []
            for i in range(n_frames):
                ta, tb = pair(i, track=True)
                if progress is not None:
                    progress(i + 1, n_frames, ta, tb, False)
                sa.append(ta)
                sb.append(tb)
                diffs.append(tb - ta)
            per_a.append(LatencyStats.from_samples(sa))
            per_b.append(LatencyStats.from_samples(sb))
            raw_a.append(sa)
            raw_b.append(sb)

    def med(stats: list[LatencyStats]) -> LatencyStats:
        return LatencyStats(
            n=stats[0].n,
            p50_ms=statistics.median(s.p50_ms for s in stats), p95_ms=statistics.median(s.p95_ms for s in stats),
            mean_ms=statistics.median(s.mean_ms for s in stats), std_ms=statistics.median(s.std_ms for s in stats),
            min_ms=min(s.min_ms for s in stats), max_ms=max(s.max_ms for s in stats),
        )

    return ABABResult(a=med(per_a), b=med(per_b), per_repeat_a=per_a, per_repeat_b=per_b, vram_a=vram_a,
                      vram_b=vram_b, paired_diff_p50_ms=float(np.median(diffs)), order=order,
                      samples_a_ms=raw_a, samples_b_ms=raw_b)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def _selftest() -> dict[str, Any]:
    """CPU-only sanity check of the timing machinery (no CUDA initialisation)."""

    def sleep_ms(ms: float) -> Callable[[Any], None]:
        def f(_: Any) -> None:
            time.sleep(ms / 1e3)
        return f

    res = abab_compare(sleep_ms(2.0), sleep_ms(4.0), inputs=[0, 1, 2], device="cpu", n_warmup=3, n_frames=20,
                       n_repeats=3, order="ABBA")
    if not 1.5 < res.ratio_p50 < 2.6:
        raise AssertionError(f"ABAB selftest: expected ratio ~2, got {res.ratio_p50:.3f}")
    if res.vram_a.peak_alloc_bytes != 0 or len(res.per_repeat_b) != 3:
        raise AssertionError("ABAB selftest: CPU path should not report VRAM / wrong repeat count")
    if not (len(res.samples_a_ms) == len(res.samples_b_ms) == 3 and all(len(s) == 20 for s in res.samples_b_ms)
            and all(LatencyStats.from_samples(s) == p for s, p in zip(res.samples_a_ms, res.per_repeat_a))
            and all(LatencyStats.from_samples(s) == p for s, p in zip(res.samples_b_ms, res.per_repeat_b))):
        raise AssertionError("ABAB selftest: raw samples do not reproduce the per-repeat statistics")
    single = profile_single(lambda x: torch.ones(64, 64) @ torch.ones(64, 64), [0], device="cpu", n_warmup=2,
                            n_frames=10)
    gflops = count_gflops(lambda: torch.ones(64, 64) @ torch.ones(64, 64))
    expected = 2 * 64 ** 3 / 1e9
    if abs(gflops - expected) > 1e-12:
        raise AssertionError(f"GFLOPs selftest: {gflops} != {expected}")
    return {"ok": True, "ratio_p50": res.ratio_p50, "abab_summary": res.summary(),
            "single": single.summary(), "gflops_64_matmul": gflops,
            "cuda_initialized": torch.cuda.is_initialized()}


def _jitter(device: str, size: int, n_frames: int, n_warmup: int) -> dict[str, Any]:
    """vGPU stability probe (council G0 checklist): matmul p50/p95 and jitter ratio."""
    d = _device(device)
    apply_vram_budget(d)
    a = torch.randn(size, size, device=d, dtype=torch.float16)
    prof = profile_single(lambda x: x @ x, [a], device=d, n_warmup=n_warmup, n_frames=n_frames)
    return {"device": device_info(d), **prof.summary(), "abab_mandatory": prof.latency.jitter > JITTER_ABAB_MANDATORY,
            "latency": asdict(prof.latency)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="roadobs.profiling")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="CPU-only self test")
    j = sub.add_parser("jitter", help="GPU matmul jitter probe (submit via scripts/gpu_queue_runner.py)")
    j.add_argument("--device", default="cuda")
    j.add_argument("--size", type=int, default=4096)
    j.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    j.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    args = ap.parse_args(argv)
    out = _selftest() if args.cmd == "selftest" else _jitter(args.device, args.size, args.frames, args.warmup)
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
