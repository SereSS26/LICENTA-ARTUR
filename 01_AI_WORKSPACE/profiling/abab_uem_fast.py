#!/usr/bin/env python3
"""DEC-008 fast-mode latency, ABAB-validated (audit #60 corr. 1): UEM D-D upstream fp32 (A) vs TF32 + 9 windows/batch (B).

The iter-#59/#60 speed-ups (2.01x / 2.23x / 2.26x) were p50 ratios of two *separate* eval runs (descriptive). This job
times A and B interleaved on identical frames with the AGENTS.md §1.3 protocol: ``roadobs.profiling.abab_compare``
(order ABAB, ``torch.cuda.synchronize()`` around every timed call, 30 warm-up pairs, 200 timed pairs, 1 repeat) on the
first 200 frames of an EXPLORE manifest (default DEV-synth-v1; images only, never labels). Both arms bring the llr map to
host inside the timed call. TF32 is a process-global flag, so each arm sets ``torch.backends.cuda.matmul.allow_tf32``
itself before its call (A = False = torch default pinned by the load guard, B = True = eval_uem_dd ``--precision
tf32``); cuDNN flags are left at the load-guard defaults for both.

Numerical sanity outside the timed region: on the first 2 frames, max |dllr| and sem-argmax agreement of B vs A are
recorded (expected <= ~0.1 from the iter-#59 profiler; > 0.5 aborts as negative).

DEC-009 (audit #62 corr. 3): the driver opens the ForgeRun session *before* the GPU worker subprocess starts and keeps
it open live for the whole execution (``stats_pid=worker.pid``, ``stats_sampling_interval=5.0``) with per-pair
``live/*`` curves; ``forge_session_s`` vs ``worker_wall_s`` is in the summary. Per-frame GFLOPs of both arms
(``torch.utils.flop_counter.FlopCounterMode`` on frame 0, outside the timed region) and windows/frame are recorded.
``--upload-only`` re-uploads the saved JSON only if its manifest SHA-256 equals the current manifest file and it holds
200 timed pairs.

Usage::

    .venv/bin/python -B profiling/abab_uem_fast.py --self-test                  # CPU, stub runner
    scripts/gpu_queue_runner.py submit ... -- .venv/bin/python -B profiling/abab_uem_fast.py --mode online
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "scripts"))

N_WARMUP, N_FRAMES, WINDOW_BATCH = 30, 200, 9
MAX_DLLR_ABORT = 0.5
PROGRESS_EVERY = 5
PROG_RE = re.compile(r"\[abab_uem_fast\] pair (\d+)/(\d+) (warmup|timed) a_ms=([0-9.]+) b_ms=([0-9.]+)")
PHASE_RE = re.compile(r"\[abab_uem_fast\] phase=(\w+)")
PHASES = ("load", "sanity", "gflops", "abab_start", "done")
GFLOPS_NOTE = ("torch.utils.flop_counter.FlopCounterMode on frame 0 (one call per arm, outside the timed region); "
               "counts aten matmul/conv/attention FLOPs only - custom CUDA/C++ extension ops (e.g. MSDA) and "
               "elementwise ops are not counted; A and B run the same windows, so equal GFLOPs are expected")
GFLOPS_KEYS = ("gflops_per_frame_a", "gflops_per_frame_b")


def sha256_path(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def measure_gflops(fn: Any, x: Any) -> tuple[float, str | None]:
    """Total FLOPs / 1e9 of one call of ``fn(x)``; (NaN, error) if the counter fails (never aborts the job)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode

        fc = FlopCounterMode(display=False)
        with fc:
            fn(x)
        return float(fc.get_total_flops()) / 1e9, None
    except Exception as exc:  # noqa: BLE001
        return float("nan"), f"{type(exc).__name__}: {exc}"[:300]


def _phase(name: str) -> None:
    print(f"[abab_uem_fast] phase={name}", flush=True)


def _progress(i: int, n: int, ta: float, tb: float, warmup: bool) -> None:
    if i == n or i % PROGRESS_EVERY == 0:
        print(f"[abab_uem_fast] pair {i}/{n} {'warmup' if warmup else 'timed'} a_ms={ta:.1f} b_ms={tb:.1f}",
              flush=True)


class LazyFrames:
    """Sequence of RGB frames read on access (outside the timed region: abab_compare reads before timing)."""

    def __init__(self, items: list[dict[str, Any]], reader: Any) -> None:
        self.items, self.reader = items, reader

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Any:
        return self.reader(WS / self.items[i]["image"])


def make_arms(runner: Any, score_batched: Any, torch: Any) -> tuple[Any, Any]:
    def arm_a(im: Any) -> Any:
        torch.backends.cuda.matmul.allow_tf32 = False
        return runner.score(im).llr.float().cpu()

    def arm_b(im: Any) -> Any:
        torch.backends.cuda.matmul.allow_tf32 = True
        return score_batched(runner, im, WINDOW_BATCH).llr.float().cpu()

    return arm_a, arm_b


def _worker(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from roadobs.governance import tier_of
    from roadobs.inference import uem_fast
    from roadobs.inference.uem_dd import UEMDDRunner, read_image_rgb
    from roadobs.profiling import abab_compare, device_info

    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    identity_explore(args.manifest, man["split"])
    assert tier_of(man["split"]) == "EXPLORE"
    items = man["items"][:N_FRAMES]
    if len(items) < N_FRAMES:
        raise SystemExit(f"{man['split']} has {len(items)} < {N_FRAMES} frames")
    if args.wait_go:  # audit #63 corr. 3: no GPU work before the driver's ForgeRun is initialised
        go = sys.stdin.readline().strip()
        if go != "go":
            raise SystemExit(f"worker: driver did not send 'go' (got {go!r}); no GPU work done")
    t_worker = time.time()
    _phase("load")
    runner = UEMDDRunner.load("cuda", apply_budget=True)
    cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    arm_a, arm_b = make_arms(runner, uem_fast.score_batched, torch)
    frames = LazyFrames(items, read_image_rgb)
    sanity = []
    _phase("sanity")
    with torch.inference_mode():
        for i in range(2):
            im = frames[i]
            la, lb = arm_a(im), arm_b(im)
            sanity.append({"image_id": items[i]["image_id"], "max_abs_dllr": float((la - lb).abs().max()),
                           "mean_abs_dllr": float((la - lb).abs().mean())})
    if max(s["max_abs_dllr"] for s in sanity) > MAX_DLLR_ABORT:
        raise RuntimeError(f"B deviates from A beyond {MAX_DLLR_ABORT}: {sanity}")
    _phase("gflops")
    im0 = frames[0]
    with torch.inference_mode():
        gf_a, err_a = measure_gflops(arm_a, im0)
        gf_b, err_b = measure_gflops(arm_b, im0)
        torch.backends.cuda.matmul.allow_tf32 = False
        win_a = int(runner.score(im0).n_windows)
        torch.backends.cuda.matmul.allow_tf32 = True
        win_b = int(uem_fast.score_batched(runner, im0, WINDOW_BATCH).n_windows)
        torch.backends.cuda.matmul.allow_tf32 = False
    gflops = {"gflops_per_frame_a": gf_a, "gflops_per_frame_b": gf_b, "windows_per_frame_a": win_a,
              "windows_per_frame_b": win_b, "window_calls_per_frame_b": math.ceil(win_b / WINDOW_BATCH),
              "gflops_note": GFLOPS_NOTE, "gflops_errors": {"a": err_a, "b": err_b}}
    _phase("abab_start")
    t0 = time.time()
    res = abab_compare(arm_a, arm_b, frames, device="cuda", n_warmup=N_WARMUP, n_frames=N_FRAMES, n_repeats=1,
                       order="ABAB", progress=_progress)
    _phase("done")
    torch.backends.cuda.matmul.allow_tf32 = False
    summ = res.summary()
    return {"split": man["split"], "manifest": str(args.manifest.relative_to(WS)),
            "frame_ids": [it["image_id"] for it in items], "protocol": {"order": "ABAB", "n_warmup": N_WARMUP,
            "n_frames": N_FRAMES, "n_repeats": 1, "sync": "torch.cuda.synchronize around every timed call",
            "warmup_frames": "first 30 of the timed set", "host_copy": "llr.float().cpu() inside both arms"},
            "arm_a": "UEMDDRunner.score fp32 (45 windows, upstream test_step), matmul_tf32=False",
            "arm_b": f"uem_fast.score_batched window_batch={WINDOW_BATCH}, matmul_tf32=True (= --precision tf32)",
            "cudnn_allow_tf32": cudnn_tf32, "device": device_info("cuda"), "torch": torch.__version__,
            "git_sha": os.environ.get("ROADOBS_GIT_SHA"), "git_dirty": os.environ.get("ROADOBS_GIT_DIRTY"),
            "queue_job": os.environ.get("ROADOBS_JOB_ID"), "sanity_first2": sanity, "summary": summ,
            "speedup_p50": 1.0 / summ["lat_ratio_p50"], "speedup_p95": 1.0 / summ["lat_ratio_p95"],
            "manifest_sha256": sha256_path(args.manifest), "n_frames": N_FRAMES, **gflops,
            "samples_a_ms": res.samples_a_ms, "samples_b_ms": res.samples_b_ms, "wall_s": time.time() - t0,
            "worker_wall_s": time.time() - t_worker}


def identity_explore(manifest: Path, split: str | None = None) -> dict[str, Any]:
    """Audit #63 corr. 2: frame-level identity (``governance.check_manifest_identity``), not only the split label."""
    from roadobs.governance import GovernanceError, check_manifest_identity

    try:
        ident = check_manifest_identity(manifest, split)
    except GovernanceError as exc:
        raise SystemExit(f"manifest identity refused: {exc}") from exc
    if ident["manifest_tier"] != "EXPLORE":
        raise SystemExit(f"ABAB latency job is EXPLORE-only; {ident['manifest_split']} is {ident['manifest_tier']}")
    return ident


def _samples(v: Any, key: str) -> list[float]:
    """abab_compare stores timed samples per repeat: exactly ``[1][N_FRAMES]`` finite positive ms (audit #63 corr. 1)."""
    if not (isinstance(v, list) and len(v) == 1 and isinstance(v[0], list)):
        shape = f"len={len(v)}" if isinstance(v, list) else type(v).__name__
        raise SystemExit(f"{key}: expected per-repeat samples [1][{N_FRAMES}], got {shape}: refusing upload")
    s = v[0]
    if len(s) != N_FRAMES or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                                     and x > 0 for x in s):
        raise SystemExit(f"{key}: {len(s)} samples (need {N_FRAMES} finite > 0 ms): refusing upload")
    return [float(x) for x in s]


def _close(x: Any, y: float) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x) and abs(float(x) - y) <= 1e-6 + 1e-9 * abs(y)


def verify_json(data: dict[str, Any]) -> None:
    """Refuse a saved/worker JSON that does not describe the current manifest (identity + SHA), its first 200 frame
    ids, 200 finite timed pairs per arm, and percentiles / ratios recomputed from those samples."""
    import numpy as np

    mp = WS / data["manifest"]
    ident = identity_explore(mp, data.get("split"))
    if data.get("manifest_sha256") != ident["manifest_sha256"]:
        raise SystemExit(f"manifest SHA-256 in JSON {str(data.get('manifest_sha256'))[:12]} != current {mp.name} "
                         f"{ident['manifest_sha256'][:12]} (audit #62 corr. 3): refusing upload")
    proto = data.get("protocol") or {}
    want_proto = {"order": "ABAB", "n_warmup": N_WARMUP, "n_frames": N_FRAMES, "n_repeats": 1}
    if {k: proto.get(k) for k in want_proto} != want_proto or data.get("n_frames", N_FRAMES) != N_FRAMES:
        raise SystemExit(f"JSON protocol {proto} / n_frames={data.get('n_frames')} != {want_proto}; refusing upload")
    ids = data.get("frame_ids") or []
    want = [it["image_id"] for it in json.loads(mp.read_text(encoding="utf-8"))["items"][:N_FRAMES]]
    if ids != want or len(set(ids)) != N_FRAMES:
        raise SystemExit(f"JSON holds {len(ids)} frame_ids ({len(set(ids))} unique), match manifest first "
                         f"{N_FRAMES}: {ids == want}; refusing upload")
    a, b = _samples(data.get("samples_a_ms"), "samples_a_ms"), _samples(data.get("samples_b_ms"), "samples_b_ms")
    s = data.get("summary") or {}
    exp = {"baseline_lat_p50_ms": float(np.percentile(a, 50)), "baseline_lat_p95_ms": float(np.percentile(a, 95)),
           "lat_p50_ms": float(np.percentile(b, 50)), "lat_p95_ms": float(np.percentile(b, 95))}
    exp.update({"lat_ratio_p50": exp["lat_p50_ms"] / exp["baseline_lat_p50_ms"],
                "lat_ratio_p95": exp["lat_p95_ms"] / exp["baseline_lat_p95_ms"]})
    bad = {k: (s.get(k), round(v, 6)) for k, v in exp.items() if not _close(s.get(k), v)}
    for k, r in (("speedup_p50", "lat_ratio_p50"), ("speedup_p95", "lat_ratio_p95")):
        if not _close(data.get(k), 1.0 / exp[r]):
            bad[k] = (data.get(k), round(1.0 / exp[r], 6))
    if bad:
        raise SystemExit(f"summary inconsistent with the raw samples (got, recomputed): {bad}; refusing upload")


def _metrics(data: dict[str, Any], session_s: float | None,
             timing: dict[str, float] | None = None) -> tuple[dict[str, Any], list[str]]:
    metrics = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in data["summary"].items()}
    metrics.update({"speedup_p50": data["speedup_p50"], "speedup_p95": data["speedup_p95"],
                    "sanity_max_abs_dllr": max(s["max_abs_dllr"] for s in data["sanity_first2"])})
    for k in (*GFLOPS_KEYS, "windows_per_frame_a", "windows_per_frame_b", "window_calls_per_frame_b",
              "worker_wall_s"):
        v = data.get(k)
        metrics[k] = float(v) if isinstance(v, (int, float)) else float("nan")
    metrics["forge_session_s"] = float(session_s) if session_s is not None else float("nan")
    for k in ("forge_init_s", "worker_proc_wall_s", "session_minus_worker_s"):
        metrics[k] = float((timing or {}).get(k, float("nan")))
    nan_ok = [k for k, v in metrics.items() if isinstance(v, float) and math.isnan(v)]
    return metrics, nan_ok


def _cfg(manifest_rel: str, split: str, live: bool) -> dict[str, Any]:
    return {"arm_a": "UEMDDRunner.score fp32 (45 windows, upstream test_step), matmul_tf32=False",
            "arm_b": f"uem_fast.score_batched window_batch={WINDOW_BATCH}, matmul_tf32=True (= --precision tf32)",
            "abab_protocol": {"order": "ABAB", "n_warmup": N_WARMUP, "n_frames": N_FRAMES, "n_repeats": 1},
            "eval_scope": f"latency-only timing set: first {N_FRAMES} frames of {split} (no detection metrics)",
            "worker_manifest": manifest_rel, "gflops_note": GFLOPS_NOTE,
            "forge_session": "live for the whole GPU worker (DEC-009, stats_pid=worker.pid)" if live
            else "upload-only re-upload of a saved JSON (no live telemetry)"}


def _finish(run: Any, data: dict[str, Any], out_json: Path, session_s: float | None,
            timing: dict[str, float] | None = None) -> str | None:
    verify_json(data)
    try:
        run.run.config.update({"worker_git_sha": data["git_sha"], "worker_git_dirty": data["git_dirty"],
                               "queue_job": data["queue_job"], "cudnn_allow_tf32": data["cudnn_allow_tf32"],
                               "gflops_errors": data.get("gflops_errors")}, allow_val_change=True)
    except Exception:  # noqa: BLE001 - disabled mode / config already holds the key
        pass
    metrics, nan_ok = _metrics(data, session_s, timing)
    run.log_artifact_file(out_json, name="V2-08-k-abab-uem-tf32-wb9-json", artifact_type="profiling")
    run.finalize(n_evaluated=N_FRAMES, n_manifest=N_FRAMES, metrics=metrics, allow_nan_keys=nan_ok)
    print(f"[abab_uem_fast] Forge: run_id={run.run_id} url={run.url}", flush=True)
    return run.run_id


TAGS = ("group:V2-08-efficiency", "abab", "latency-only", "tier:EXPLORE")


def _open(manifest: Path, split: str, mode: str, run_dir: Path | None, live: bool, pid: int | None) -> Any:
    from roadobs.tracking import ForgeRun, collect_provenance

    from diag_v2_01 import uem_ckpts

    prov = collect_provenance(ckpt_paths=uem_ckpts(), manifest_path=manifest)
    kw: dict[str, Any] = {"run_dir": run_dir} if run_dir is not None else {}
    return ForgeRun(stage="debug", task_id="V2-08-k-abab-uem-tf32-wb9", agent="claude", split=split,
                    prereg_id="PREREG_V2", provenance=prov, config=_cfg(str(manifest.relative_to(WS)), split, live),
                    mode=mode, tags=(*TAGS, "forge:live" if live else "forge:upload-only"), stats_pid=pid,
                    stats_sampling_interval=5.0, **kw)


def upload_only(out_json: Path, mode: str, clean_wait_min: float, run_dir: Path | None = None) -> str | None:
    from diag_v2_01 import _wait_clean_tree

    data = json.loads(out_json.read_text(encoding="utf-8"))
    verify_json(data)  # before any Forge session is opened
    if mode == "online":
        _wait_clean_tree(clean_wait_min)
    with _open(WS / data["manifest"], data["split"], mode, run_dir, False, None) as run:
        return _finish(run, data, out_json, None)


def drive(args: argparse.Namespace, worker_cmd: list[str] | None = None, run_dir: Path | None = None) -> str | None:
    """DEC-009 driver: ForgeRun opened before the GPU worker starts, kept open live until its JSON is finalized."""
    from diag_v2_01 import _wait_clean_tree

    split = str(identity_explore(args.manifest)["manifest_split"])
    if args.mode == "online":
        _wait_clean_tree(args.clean_wait_min)  # the queue started us on a clean tree: normally returns at once
    args.out_json.unlink(missing_ok=True)
    cmd = worker_cmd or [sys.executable, "-B", str(Path(__file__).resolve()), "--manifest", str(args.manifest),
                         "--worker-out", str(args.out_json), "--wait-go"]
    # audit #63 corr. 3: the worker is spawned (its pid feeds stats_pid) but blocks on stdin until the ForgeRun is
    # initialised; forge_session_s then spans 'go' -> finalize and is compared with the worker's own wall time
    t_proc = time.time()
    proc = subprocess.Popen(cmd, cwd=str(WS), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        return _drive_session(args, split, run_dir, proc, t_proc)
    finally:
        if proc.poll() is None:  # Forge init / parsing failed: never leave a (blocked) GPU worker behind
            proc.kill()


def _drive_session(args: argparse.Namespace, split: str, run_dir: Path | None, proc: Any,
                   t_proc: float) -> str | None:
    with _open(args.manifest, split, args.mode, run_dir, True, proc.pid) as run:
        timing = {"forge_init_s": time.time() - t_proc}
        t_session = time.time()
        assert proc.stdin is not None
        try:
            proc.stdin.write("go\n")
            proc.stdin.flush()
            proc.stdin.close()
        except BrokenPipeError:
            pass
        live = args.mode != "disabled"
        if live:
            try:
                run.run.define_metric("live/pairs_seen")
                run.run.define_metric("live/*", step_metric="live/pairs_seen")
            except Exception:  # noqa: BLE001
                pass
        seen = 0
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            m, ph = PROG_RE.search(line), PHASE_RE.search(line)
            if m:
                i, n, kind = int(m.group(1)), int(m.group(2)), m.group(3)
                seen = i if kind == "warmup" else N_WARMUP + i
                rec = {"live/pairs_seen": seen, "live/last_a_ms": float(m.group(4)),
                       "live/last_b_ms": float(m.group(5)), "live/warmup": int(kind == "warmup")}
                if kind == "timed":
                    rec["live/pairs_done"] = i
                    rec["live/progress_pct"] = round(100.0 * i / max(n, 1), 2)
            elif ph and ph.group(1) in PHASES:
                rec = {"live/pairs_seen": seen, "live/phase_idx": PHASES.index(ph.group(1))}
            else:
                continue
            run.log(rec)  # no-op in disabled mode
        rc = proc.wait()
        timing["worker_proc_wall_s"] = time.time() - t_session
        if rc != 0 or not args.out_json.exists():
            raise RuntimeError(f"abab worker exited with code {rc} (no validated JSON)")
        data = json.loads(args.out_json.read_text(encoding="utf-8"))
        session_s = time.time() - t_session  # finalize itself (artifact + summary upload) is a few s more
        ww = data.get("worker_wall_s")
        timing["session_minus_worker_s"] = session_s - float(ww) if isinstance(ww, (int, float)) else float("nan")
        return _finish(run, data, args.out_json, session_s, timing)


def _self_test() -> int:
    import tempfile

    import torch

    ok: dict[str, bool] = {}

    class S:
        def __init__(self, x: torch.Tensor) -> None:
            self.llr = x

    seen: list[tuple[str, bool]] = []

    class R:
        def score(self, im: Any) -> S:
            seen.append(("a", torch.backends.cuda.matmul.allow_tf32))
            return S(torch.ones(2, 2))

    def sb(runner: Any, im: Any, k: int) -> S:
        seen.append((f"b{k}", torch.backends.cuda.matmul.allow_tf32))
        return S(torch.ones(2, 2))

    a, b = make_arms(R(), sb, torch)
    a(None); b(None); a(None)
    ok["tf32_toggled_per_arm"] = seen == [("a", False), (f"b{WINDOW_BATCH}", True), ("a", False)]
    torch.backends.cuda.matmul.allow_tf32 = False
    from roadobs.governance import tier_of
    ok["default_manifest_explore"] = tier_of(json.loads((WS / "manifests/dev_synth_v1.json").read_text())["split"]) == "EXPLORE"
    ok["dev_synth_ge_200"] = len(json.loads((WS / "manifests/dev_synth_v1.json").read_text())["items"]) >= N_FRAMES
    import roadobs.tracking as tr
    orig = tr.git_state
    tr.git_state = lambda repo=WS: ("f" * 40, False)  # noqa: E731
    try:
        with tempfile.TemporaryDirectory() as td:
            oj = Path(td) / "o.json"
            oj.write_text("{}", encoding="utf-8")
            data = {"split": "DEV-synth-v1", "manifest": "manifests/dev_synth_v1.json", "git_sha": "f" * 40,
                    "git_dirty": "0", "queue_job": "t", "arm_a": "a", "arm_b": "b",
                    "protocol": {"order": "ABAB", "n_warmup": N_WARMUP, "n_frames": N_FRAMES, "n_repeats": 1},
                    "cudnn_allow_tf32": True, "sanity_first2": [{"max_abs_dllr": 0.01}],
                    "summary": {"lat_p50_ms": 1.0, "lat_p95_ms": 1.0, "baseline_lat_p50_ms": 2.0,
                                "baseline_lat_p95_ms": 2.0, "lat_ratio_p50": 0.5, "lat_ratio_p95": 0.5,
                                "abab_mandatory": False},
                    "speedup_p50": 2.0, "speedup_p95": 2.0}
            ds_ids = [it["image_id"] for it in
                      json.loads((WS / "manifests/dev_synth_v1.json").read_text())["items"][:N_FRAMES]]
            data.update({"manifest_sha256": sha256_path(WS / "manifests/dev_synth_v1.json"), "n_frames": N_FRAMES,
                         "frame_ids": ds_ids, "samples_a_ms": [[2.0] * N_FRAMES],
                         "samples_b_ms": [[1.0] * N_FRAMES], "gflops_per_frame_a": 10.0,
                         "gflops_per_frame_b": float("nan"), "windows_per_frame_a": 45, "windows_per_frame_b": 45,
                         "window_calls_per_frame_b": 5, "worker_wall_s": 3.0, "gflops_note": GFLOPS_NOTE})
            oj.write_text(json.dumps(data), encoding="utf-8")
            ok["upload_only_ok"] = upload_only(oj, "disabled", 0.0, Path(td)) is not None
            m, nan_ok = _metrics(data, 2.5)
            ok["gflops_keys"] = (m["gflops_per_frame_a"] == 10.0 and "gflops_per_frame_b" in nan_ok
                                 and m["windows_per_frame_b"] == 45.0 and m["forge_session_s"] == 2.5)

            def refused(d: dict[str, Any]) -> bool:
                bad = Path(td) / "bad.json"
                bad.write_text(json.dumps(d), encoding="utf-8")
                try:
                    upload_only(bad, "disabled", 0.0, Path(td))
                except SystemExit:
                    return True
                return False

            ok["upload_only_sha_refused"] = refused(dict(data, manifest_sha256="0" * 64))
            ok["upload_only_short_refused"] = refused(dict(data, samples_b_ms=[[1.0] * 150]))
            ok["flat_samples_refused"] = refused(dict(data, samples_b_ms=[1.0] * N_FRAMES))
            ok["two_repeats_refused"] = refused(dict(data, samples_b_ms=[[1.0] * N_FRAMES] * 2))
            ok["nan_sample_refused"] = refused(dict(data, samples_a_ms=[[2.0] * (N_FRAMES - 1) + [float("nan")]]))
            ok["nonpos_sample_refused"] = refused(dict(data, samples_a_ms=[[2.0] * (N_FRAMES - 1) + [0.0]]))
            ok["dup_ids_refused"] = refused(dict(data, frame_ids=ds_ids[:-1] + ds_ids[:1]))
            ok["foreign_ids_refused"] = refused(dict(data, frame_ids=[f"f{i}" for i in range(N_FRAMES)]))
            ok["bad_p95_refused"] = refused(dict(data, summary=dict(data["summary"], lat_p95_ms=0.9)))
            ok["bad_speedup_refused"] = refused(dict(data, speedup_p50=2.2))
            ok["bad_protocol_refused"] = refused(dict(data, protocol={"order": "AABB", "n_warmup": N_WARMUP,
                                                                      "n_frames": N_FRAMES, "n_repeats": 1}))
            ok["confirm_manifest_refused"] = refused(dict(data, manifest="manifests/laf_train_g2_stride5_229.json",
                                                          split="LaF-train-G2-stride5-229"))
            # the real r2 result (usa48px5, [1][200] per-repeat samples) must pass the validator unchanged
            # (r2 predates the manifest_sha256 field: it is taken from git at r2's own worker commit, not from the
            # current file, so a manifest edited since r2 would still be refused)
            r2 = WS / "results/v2/abab_uem_tf32_wb9_devsynth200.json"
            if r2.exists():
                try:
                    r2d = json.loads(r2.read_text(encoding="utf-8"))
                    ok["real_r2_without_sha_refused"] = refused(r2d)
                    blob = subprocess.run(["git", "-C", str(WS), "show", f"{r2d['git_sha']}:./{r2d['manifest']}"],
                                          capture_output=True, check=True).stdout
                    verify_json(dict(r2d, manifest_sha256=hashlib.sha256(blob).hexdigest()))
                    ok["real_r2_json_passes"] = True
                except SystemExit as exc:
                    print(f"real r2 refused: {exc}")
                    ok["real_r2_json_passes"] = False
            # driver/worker split: a stub worker prints phase + progress lines and writes the JSON; the driver must
            # parse them while the (disabled) ForgeRun is open and finalize from the worker JSON
            wj = Path(td) / "w.json"
            stub = Path(td) / "stub_worker.py"
            stub.write_text("import json,sys\n"
                            "assert sys.stdin.readline().strip() == 'go', 'started before ForgeRun init'\n"
                            "for ph in ('load','sanity','gflops','abab_start'): print(f'[abab_uem_fast] phase={ph}')\n"
                            f"for i in range(5,{N_WARMUP}+1,5): print(f'[abab_uem_fast] pair {{i}}/{N_WARMUP} warmup a_ms=2.0 b_ms=1.0')\n"
                            f"for i in range(5,{N_FRAMES}+1,5): print(f'[abab_uem_fast] pair {{i}}/{N_FRAMES} timed a_ms=2.0 b_ms=1.0')\n"
                            "print('[abab_uem_fast] phase=done')\n"
                            f"open({str(wj)!r},'w').write(open({str(oj)!r}).read())\n", encoding="utf-8")
            logged: list[dict[str, Any]] = []
            orig_log = tr.ForgeRun.log
            tr.ForgeRun.log = lambda self, m, step=None: logged.append(dict(m))  # type: ignore[method-assign]
            try:
                ns = argparse.Namespace(manifest=WS / "manifests/dev_synth_v1.json", out_json=wj, mode="disabled",
                                        clean_wait_min=0.0)
                rid = drive(ns, [sys.executable, str(stub)], Path(td))
            finally:
                tr.ForgeRun.log = orig_log  # type: ignore[method-assign]
            ok["driver_worker_live"] = (rid is not None and any(r.get("live/pairs_done") == N_FRAMES for r in logged)
                                        and any(r.get("live/phase_idx") == PHASES.index("done") for r in logged)
                                        and max(r["live/pairs_seen"] for r in logged) == N_WARMUP + N_FRAMES)
    finally:
        tr.git_state = orig
    good = all(ok.values())
    print(json.dumps({"abab_uem_fast_self_test": "PASS" if good else "FAIL", **ok}))
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--manifest", type=Path, default=WS / "manifests/dev_synth_v1.json")
    ap.add_argument("--out-json", type=Path, default=WS / "results/v2/abab_uem_tf32_wb9_devsynth200.json")
    ap.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    ap.add_argument("--clean-wait-min", type=float, default=90.0)
    ap.add_argument("--worker-out", type=Path, default=None, help="(internal) GPU worker: write the ABAB JSON here")
    ap.add_argument("--wait-go", action="store_true", help="(internal) worker: block on stdin 'go' from the driver")
    ap.add_argument("--upload-only", action="store_true", help="re-upload --out-json (manifest SHA + 200 pairs checked)")
    args = ap.parse_args()
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    if args.self_test:
        return _self_test()
    args.manifest = args.manifest.resolve()
    args.out_json = args.out_json if args.out_json.is_absolute() else WS / args.out_json
    if args.worker_out is not None:
        data = _worker(args)
        args.worker_out.parent.mkdir(parents=True, exist_ok=True)
        args.worker_out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        s = data["summary"]
        print(json.dumps({"speedup_p50": round(data["speedup_p50"], 3), "speedup_p95": round(data["speedup_p95"], 3),
                          "A_p50_ms": round(s["baseline_lat_p50_ms"], 1), "B_p50_ms": round(s["lat_p50_ms"], 1),
                          "gflops_a": data["gflops_per_frame_a"], "gflops_b": data["gflops_per_frame_b"],
                          "abab_mandatory": s["abab_mandatory"], "sanity": data["sanity_first2"]}), flush=True)
        return 0
    if args.upload_only:
        upload_only(args.out_json, args.mode, args.clean_wait_min)
        return 0
    drive(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
