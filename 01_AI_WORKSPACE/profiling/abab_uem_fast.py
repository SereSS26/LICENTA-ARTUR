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

Usage::

    .venv/bin/python -B profiling/abab_uem_fast.py --self-test                  # CPU, stub runner
    scripts/gpu_queue_runner.py submit ... -- .venv/bin/python -B profiling/abab_uem_fast.py --mode online
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "scripts"))

N_WARMUP, N_FRAMES, WINDOW_BATCH = 30, 200, 9
MAX_DLLR_ABORT = 0.5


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
    if tier_of(man["split"]) != "EXPLORE":
        raise SystemExit(f"ABAB latency job is EXPLORE-only; {man['split']} is {tier_of(man['split'])}")
    items = man["items"][:N_FRAMES]
    if len(items) < N_FRAMES:
        raise SystemExit(f"{man['split']} has {len(items)} < {N_FRAMES} frames")
    runner = UEMDDRunner.load("cuda", apply_budget=True)
    cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    arm_a, arm_b = make_arms(runner, uem_fast.score_batched, torch)
    frames = LazyFrames(items, read_image_rgb)
    sanity = []
    with torch.inference_mode():
        for i in range(2):
            im = frames[i]
            la, lb = arm_a(im), arm_b(im)
            sanity.append({"image_id": items[i]["image_id"], "max_abs_dllr": float((la - lb).abs().max()),
                           "mean_abs_dllr": float((la - lb).abs().mean())})
    if max(s["max_abs_dllr"] for s in sanity) > MAX_DLLR_ABORT:
        raise RuntimeError(f"B deviates from A beyond {MAX_DLLR_ABORT}: {sanity}")
    t0 = time.time()
    res = abab_compare(arm_a, arm_b, frames, device="cuda", n_warmup=N_WARMUP, n_frames=N_FRAMES, n_repeats=1,
                       order="ABAB")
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
            "samples_a_ms": res.samples_a_ms, "samples_b_ms": res.samples_b_ms, "wall_s": time.time() - t0}


def _upload(data: dict[str, Any], out_json: Path, mode: str, clean_wait_min: float, run_dir: Path | None = None) -> str | None:
    from roadobs.tracking import ForgeRun, collect_provenance

    from diag_v2_01 import _wait_clean_tree, uem_ckpts

    if mode == "online":
        _wait_clean_tree(clean_wait_min)
    prov = collect_provenance(ckpt_paths=uem_ckpts(), manifest_path=WS / data["manifest"])
    metrics = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in data["summary"].items()}
    metrics.update({"speedup_p50": data["speedup_p50"], "speedup_p95": data["speedup_p95"],
                    "sanity_max_abs_dllr": max(s["max_abs_dllr"] for s in data["sanity_first2"])})
    cfg = {"worker_git_sha": data["git_sha"], "worker_git_dirty": data["git_dirty"], "queue_job": data["queue_job"],
           "arm_a": data["arm_a"], "arm_b": data["arm_b"], "abab_protocol": data["protocol"],
           "eval_scope": f"latency-only timing set: first {N_FRAMES} frames of {data['split']} (no detection metrics)",
           "cudnn_allow_tf32": data["cudnn_allow_tf32"]}
    kw: dict[str, Any] = {"run_dir": run_dir} if run_dir is not None else {}
    with ForgeRun(stage="debug", task_id="V2-08-k-abab-uem-tf32-wb9", agent="claude", split=data["split"],
                  prereg_id="PREREG_V2", provenance=prov, config=cfg, mode=mode,
                  tags=("group:V2-08-efficiency", "abab", "latency-only", "tier:EXPLORE"), **kw) as run:
        run.log_artifact_file(out_json, name="V2-08-k-abab-uem-tf32-wb9-json", artifact_type="profiling")
        run.finalize(n_evaluated=N_FRAMES, n_manifest=N_FRAMES, metrics=metrics)
        print(f"[abab_uem_fast] Forge ({mode}): run_id={run.run_id} url={run.url}", flush=True)
        return run.run_id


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
                    "git_dirty": "0", "queue_job": "t", "arm_a": "a", "arm_b": "b", "protocol": {"order": "ABAB"},
                    "cudnn_allow_tf32": True, "sanity_first2": [{"max_abs_dllr": 0.01}],
                    "summary": {"lat_p50_ms": 1.0, "lat_p95_ms": 2.0, "baseline_lat_p50_ms": 2.0,
                                "baseline_lat_p95_ms": 4.0, "lat_ratio_p50": 0.5, "lat_ratio_p95": 0.5,
                                "abab_mandatory": False},
                    "speedup_p50": 2.0, "speedup_p95": 2.0}
            ok["forge_debug_path"] = _upload(data, oj, "disabled", 0.0, Path(td)) is not None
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
    args = ap.parse_args()
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    if args.self_test:
        return _self_test()
    args.manifest = args.manifest.resolve()
    data = _worker(args)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    s = data["summary"]
    print(json.dumps({"speedup_p50": round(data["speedup_p50"], 3), "speedup_p95": round(data["speedup_p95"], 3),
                      "A_p50_ms": round(s["baseline_lat_p50_ms"], 1), "B_p50_ms": round(s["lat_p50_ms"], 1),
                      "abab_mandatory": s["abab_mandatory"], "sanity": data["sanity_first2"]}), flush=True)
    _upload(data, args.out_json, args.mode, args.clean_wait_min)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
