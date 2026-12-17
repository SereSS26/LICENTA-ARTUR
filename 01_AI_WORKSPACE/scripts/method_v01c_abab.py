#!/usr/bin/env python3
"""METHOD VoI / step V-01c-2b-3: ABAB latency of the deployed arms vs UEM D-D on DEV-real (AMD-METHOD-V-01c-3 §Latency,
format fixed by AMD-METHOD-V-01c-3b). Writes the ABAB JSON that ``method_v01c_analyze.py run --split dev-real
--latency`` reads after a pin-only commit; C1 / C2 of H-v1 need it (else ``PENDING_LATENCY``).

Protocol (= ``method_v01c_analyze.LAT_PROTOCOL``, checked in the self-test)
----------------------------------------------------------------------
* ``roadobs.profiling.abab_compare``, order ``ABAB``, ``torch.cuda.synchronize()`` around every timed call, 30 warm-up
  frames, 200 timed frames = the first 200 frames of the DEV-real manifest in order (images only), ``n_repeats = 1``,
  one ``abab_compare`` per measured arm, all arms in this single job: ``voi_K41``, ``voi_K18``, ``band`` (C1 / C2),
  then ``uniform_K41`` (informative). A is re-timed next to every arm, so each ratio is paired on the same frames.
* A = UEM D-D official at ``z = 1``: ``UEMDDRunner.score`` (= upstream ``test_step``, 45 windows) + the llr to host.
* B = the arm deployed alone (no label): coarse ``z_low`` pass, ``zoomed_input``, ``arms.coarse_context``,
  ``arms.select_arms`` on this arm only, ``fusion.arm_maps`` on its windows (fine pass + read-back + calibrated
  fusion, map on host) = exactly the functions of the per-frame driver path (``method_v01c_arms.process_frame``);
  ``deploy_cpu_ms`` (map + greedy) is inside the timed call. ``4 + K <= 45`` is checked on every call.
* CPU threads fixed for A and B: the ``job`` spawns the worker with ``OMP / MKL / OPENBLAS_NUM_THREADS = 8`` (set before
  numpy / torch load) and the worker calls ``torch.set_num_threads(8)``; both are checked.

Parity before any timing (all-or-nothing, the attempt is logged ``negative`` otherwise): on the first 2 manifest
frames, B of every measured arm == the same arm of ``method_v01c_arms.process_frame`` (bit-equal fused map, fine mask,
cost and windows), and A has exactly 45 windows. ``process_frame`` needs the label (oracle arm + records), so these 2
frames are read with their label; the records are dropped unread. The 200 timed frames are read without labels.

Forge (stage ``debug``): timing, VRAM, cost and parity only (``method_v01c_arms.blind_ok``); the JSON as artifact.
Every attempt that does not end in a validated JSON (worker crash, parity failure, format refusal) is ``negative``.
The JSON is accepted by ``job`` only if ``method_v01c_analyze.validate_latency`` accepts it (percentiles and ratios
recomputed from the raw samples) and the extra checks here pass.

Subcommands: ``job`` (GPU, only via ``scripts/gpu_queue_runner.py``; spawns ``worker``, validates, uploads),
``self-test`` (CPU, fusion stand-in model, no checkpoint, no DEV-real frame; reads the DEV-real manifest id list).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

import numpy as np  # noqa: E402

import method_v01b_capture as V01B  # noqa: E402
import method_v01c_arms as ARMS  # noqa: E402
from roadobs.method import arms as AR  # noqa: E402
from roadobs.method import fusion as FU  # noqa: E402
from roadobs.method import windows as W  # noqa: E402

STEP: Final[str] = "V-01c-2b-3"
TAG: Final[str] = "abab-devreal"
FORGE_SPLIT: Final[str] = "DEV-real"
FOLD: Final[str] = "final"
N_DD: Final[int] = 45
N_PARITY: Final[int] = 2
ARMS_MEASURED: Final[tuple[str, ...]] = ("voi_K41", "voi_K18", "band", "uniform_K41")   # required first
THREAD_ENV: Final[dict[str, str]] = {"OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8"}
N_THREADS: Final[int] = 8
PROTOCOL: Final[dict[str, Any]] = {
    "order": "ABAB", "n_warmup": 30, "n_frames": 200, "n_repeats": 1, "cuda_synchronize": True,
    "torch_num_threads": N_THREADS, "env_threads": dict(THREAD_ENV),
    "baseline": "uem_dd_official_z1", "candidate": "arm_deployed_alone", "deploy_cpu_included": True}
OUT_DIR: Final[Path] = Path("results/method/v01c/abab")
OUT_JSON: Final[Path] = OUT_DIR / f"METHOD-{STEP}-{TAG}.json"
ABORT_JSON: Final[Path] = OUT_DIR / f"METHOD-{STEP}-{TAG}.abort.json"
CODE_FILES: Final[tuple[str, ...]] = (*ARMS.CODE_FILES, "scripts/method_v01c_abab.py", "src/roadobs/profiling.py",
                                      "src/roadobs/inference/uem_dd.py")
FORGE_TAGS: Final[tuple[str, ...]] = ("method:voi", f"step:{STEP}", "abab", "latency", "dev-real")
SEC_PER_PAIR_EST: Final[dict[str, float]] = {"voi_K41": 33.0, "voi_K18": 28.0, "band": 24.0, "uniform_K41": 32.0}


def ws_path(p: Path) -> Path:
    return p if p.is_absolute() else WS / p


def sha256_file(p: Path) -> str:
    return ARMS.sha256_file(p)


def require_clean(dirty: Any, where: str) -> None:
    ARMS.require_clean(dirty, where)


def code_sha256() -> dict[str, str]:
    return {f: sha256_file(WS / f) for f in CODE_FILES}


def producer_pins_ok(code: Mapping[str, str]) -> bool:
    """B is the analysed arm: every DEV-real producer pin of the analyzer == the file used here."""
    import method_v01c_analyze as AN

    pins = AN.SPLITS["dev-real"]["producer_sha256"]
    return all(s and code.get(p) == s for p, s in pins.items())


def check_threads(env: Mapping[str, str], torch_threads: int) -> bool:
    return all(env.get(k) == v for k, v in THREAD_ENV.items()) and torch_threads == N_THREADS


def timed_items(items: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return list(items[:int(PROTOCOL["n_frames"])])


# --------------------------------------------------------------------------------------------------- A and B
def baseline_fn(runner: Any) -> Callable[[np.ndarray], np.ndarray]:
    """A: UEM D-D official at z = 1 (``UEMDDRunner.score``) + the llr map to host."""
    def fn_a(img: np.ndarray) -> np.ndarray:
        s = runner.score(img)
        if s.n_windows != N_DD:
            raise RuntimeError(f"baseline ran {s.n_windows} windows != N_DD = {N_DD}")
        return s.llr.detach().cpu().numpy()
    return fn_a


def deploy_arm(runner: Any, img: np.ndarray, params: FU.MethodParams, arm: str) -> tuple[FU.ArmMap, list[tuple[int, ...]]]:
    """B: the arm deployed alone, no label; the functions of ``method_v01c_arms.process_frame`` in the same order."""
    llr_c, road_c, n_c = V01B.coarse_pass(runner, img)
    x_z = FU.zoomed_input(runner, img)
    ctx = AR.coarse_context(llr_c, road_c, params)
    sel = AR.select_arms(ctx, params, (arm,))
    rects = sel[arm]["rects"]
    maps, n_fwd = FU.arm_maps(runner, x_z, ctx.g_c, {arm: rects}, params)
    m = maps[arm]
    if n_c != W.N_COARSE or n_fwd != m.n_fine_windows or m.cost != sel[arm]["cost"] or not 0 < m.cost <= N_DD:
        raise RuntimeError(f"{arm}: coarse {n_c}, fine {n_fwd} / {m.n_fine_windows}, cost {m.cost} (budget {N_DD})")
    return m, rects


def candidate_fn(runner: Any, params: FU.MethodParams, arm: str, costs: list[int]) -> Callable[[np.ndarray], Any]:
    def fn_b(img: np.ndarray) -> Any:
        m, _ = deploy_arm(runner, img, params, arm)
        costs.append(int(m.cost))
        return m
    return fn_b


def parity_frame(runner: Any, img: np.ndarray, lbl: np.ndarray, params: FU.MethodParams, arms: Sequence[str], *,
                 image_id: str, seq_id: str, sync: Callable[[], None] = ARMS._nosync) -> dict[str, Any]:
    """B of every measured arm == the same arm of the driver's ``process_frame`` (bit-equal); A has 45 windows."""
    grid = [float(ARMS.GM.cal_grid()[0])]          # the maps do not depend on the grid; the records are dropped
    _rec, maps, _ctx, arm_rects, _llr, _xz = ARMS.process_frame(runner, img, lbl, params, grid, image_id=image_id,
                                                               seq_id=seq_id, sync=sync)
    del _rec, _xz, _llr
    bad = []
    for a in arms:
        m, rects = deploy_arm(runner, img, params, a)
        if not (ARMS.maps_equal(m, maps[a]) and [tuple(r) for r in rects] == [tuple(r) for r in arm_rects[a]]):
            bad.append(a)
    a_map = baseline_fn(runner)(img)
    a_ok = bool(a_map.shape == img.shape[:2] and np.isfinite(a_map).all())
    return {"image_id": image_id, "equal": not bad and a_ok, "arms_mismatch": bad, "baseline_ok": a_ok,
            "cost": {a: int(maps[a].cost) for a in arms}}


def arm_entry(res: Any, costs: Sequence[int], n_frames: int) -> dict[str, Any]:
    """Per-arm block of the ABAB JSON from one ``abab_compare`` (``n_repeats = 1``)."""
    if len(res.samples_a_ms) != 1 or len(res.samples_b_ms) != 1:
        raise ValueError("the protocol has exactly one repeat")
    sa, sb = list(res.samples_a_ms[0]), list(res.samples_b_ms[0])
    timed = list(costs[-n_frames:])
    if len(sa) != n_frames or len(sb) != n_frames or len(timed) != n_frames:
        raise ValueError(f"need {n_frames} timed samples / costs")
    return {"samples_a_ms": sa, "samples_b_ms": sb, "p50_a_ms": res.a.p50_ms, "p95_a_ms": res.a.p95_ms,
            "p50_b_ms": res.b.p50_ms, "p95_b_ms": res.b.p95_ms, "ratio_p50": res.ratio_p50, "ratio_p95": res.ratio_p95,
            "paired_diff_p50_ms": res.paired_diff_p50_ms, "jitter_a": res.a.jitter, "jitter_b": res.b.jitter,
            "vram_a_peak_alloc_gib": res.vram_a.peak_alloc_gib, "vram_a_peak_reserved_gib": res.vram_a.peak_reserved_gib,
            "vram_b_peak_alloc_gib": res.vram_b.peak_alloc_gib, "vram_b_peak_reserved_gib": res.vram_b.peak_reserved_gib,
            "cost_b": timed, "cost_b_mean": float(np.mean(timed)), "cost_b_max": int(max(timed)),
            "n_calls_b": len(costs)}


def measure_arm(runner: Any, params: FU.MethodParams, arm: str, imgs: Sequence[np.ndarray], *, device: Any,
                n_warmup: int, n_frames: int) -> dict[str, Any]:
    from roadobs import profiling as PR

    costs: list[int] = []
    t0 = time.time()
    res = PR.abab_compare(baseline_fn(runner), candidate_fn(runner, params, arm, costs), imgs, device=device,
                          n_warmup=n_warmup, n_frames=n_frames, n_repeats=int(PROTOCOL["n_repeats"]),
                          order=PROTOCOL["order"])
    if len(costs) != n_warmup + n_frames:
        raise RuntimeError(f"{arm}: {len(costs)} candidate calls != {n_warmup} + {n_frames}")
    return {**arm_entry(res, costs, n_frames), "wall_s": round(time.time() - t0, 1)}


def check_doc(doc: Mapping[str, Any], manifest_ids: Sequence[str]) -> dict[str, Any]:
    """The analyzer's own format check (raises ``SystemExit``) + the checks of this step."""
    import method_v01c_analyze as AN

    ratios = AN.validate_latency(doc, AN.SPLITS["dev-real"], manifest_ids)
    n = int(PROTOCOL["n_frames"])
    arms = doc["arms"]
    extra = {
        "arms_eq_measured": list(arms) == list(ARMS_MEASURED),
        "parity_ok": doc.get("parity_ok") is True and len(doc.get("parity", [])) == N_PARITY
        and all(p.get("equal") is True for p in doc["parity"]),
        "threads_ok": doc.get("threads", {}).get("ok") is True,
        "costs_ok": all(len(a["cost_b"]) == n and 0 < min(a["cost_b"]) and max(a["cost_b"]) <= N_DD
                        for a in arms.values()),
        "producer_pins_ok": doc.get("producer_pins_ok") is True and producer_pins_ok(doc.get("code_sha256", {})),
    }
    return {"ok": all(extra.values()), "checks": extra, "ratios": ratios}


# --------------------------------------------------------------------------------------------------- worker (GPU)
def worker(args: argparse.Namespace) -> int:
    import g2_d1_oracle_resolution as D1

    D1._worker_env()
    import torch

    from roadobs import profiling as PR
    from roadobs.inference.uem_dd import read_image_rgb
    from roadobs.tracking import git_state

    t_run = time.time()
    torch.set_num_threads(N_THREADS)
    git_sha, git_dirty = git_state(WS)
    require_clean(git_dirty, "worker")
    threads = {"env": {k: os.environ.get(k) for k in THREAD_ENV}, "torch_num_threads": torch.get_num_threads(),
               "torch_num_interop_threads": torch.get_num_interop_threads()}
    try:
        import cv2

        threads["cv2_num_threads"] = cv2.getNumThreads()
    except ImportError:
        pass
    threads["ok"] = check_threads(os.environ, torch.get_num_threads())
    if not threads["ok"]:
        raise SystemExit(f"refusing: CPU threads differ from the protocol: {threads}")
    code = code_sha256()
    if not producer_pins_ok(code):
        raise SystemExit("refusing: the arm modules / driver differ from the analyzer's DEV-real producer pins")
    raw, items = ARMS.load_manifest()
    ids = [it["image_id"] for it in items]
    timed = timed_items(items)
    params = FU.load_params(FOLD)
    imgs = []
    for it in timed:                                           # images only: no label of a timed frame is read
        ip = WS / it["image"]
        if sha256_file(ip) != it["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {it['image_id']}")
        imgs.append(read_image_rgb(ip))
    runner = D1._load_runner()
    dev = runner.device
    load_s = round(time.time() - t_run, 1)
    print(f"[{STEP}] loaded {len(imgs)} frames + runner in {load_s} s; threads {threads}", flush=True)

    out_path, abort_path = ws_path(OUT_JSON), ws_path(ABORT_JSON)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parity = []
    for it in items[:N_PARITY]:
        img, lbl = ARMS.load_frame(it, raw.get("label_remap", {}))
        parity.append(parity_frame(runner, img, lbl, params, ARMS_MEASURED, image_id=it["image_id"],
                                   seq_id=it["seq_id"], sync=torch.cuda.synchronize))
        del img, lbl
        print(f"[{STEP}] parity {parity[-1]}", flush=True)
        if not parity[-1]["equal"]:
            abort_path.write_text(json.dumps({"step": STEP, "aborted_in": "parity", "parity": parity,
                                              "worker_git_sha": git_sha, "worker_git_dirty": git_dirty},
                                             indent=1) + "\n", encoding="utf-8")
            return 2
    n_w, n_f = int(PROTOCOL["n_warmup"]), int(PROTOCOL["n_frames"])
    est = sum((n_w + n_f) * SEC_PER_PAIR_EST[a] for a in ARMS_MEASURED) / 3600
    print(f"[{STEP}] ABAB {list(ARMS_MEASURED)} x ({n_w} + {n_f}) pairs, est ~{est:.1f} h", flush=True)
    arms: dict[str, Any] = {}
    for a in ARMS_MEASURED:
        arms[a] = measure_arm(runner, params, a, imgs, device=dev, n_warmup=n_w, n_frames=n_f)
        e = arms[a]
        print(f"[{STEP}] {a}: A p50 {e['p50_a_ms'] / 1e3:.2f}s p95 {e['p95_a_ms'] / 1e3:.2f}s | B p50 "
              f"{e['p50_b_ms'] / 1e3:.2f}s p95 {e['p95_b_ms'] / 1e3:.2f}s | ratio p50 {e['ratio_p50']:.4f} p95 "
              f"{e['ratio_p95']:.4f} | cost {e['cost_b_mean']:.2f} | {e['wall_s'] / 60:.1f} min | elapsed "
              f"{(time.time() - t_run) / 3600:.2f} h", flush=True)
    doc = {"step": STEP, "tag": TAG, "protocol": dict(PROTOCOL), "manifest_sha256": ARMS.MANIFEST_SHA256,
           "frame_ids": [it["image_id"] for it in timed], "fold": FOLD, "fit_json_sha256": FU.FIT_JSON_SHA256,
           "worker_git_sha": git_sha, "worker_git_dirty": git_dirty,
           "worker_queue_job": os.environ.get("ROADOBS_JOB_ID"), "code_sha256": code,
           "producer_pins_ok": producer_pins_ok(code), "device": str(dev), "device_info": PR.device_info(dev),
           "threads": threads, "parity": parity, "parity_ok": all(p["equal"] for p in parity),
           "arm_order": list(ARMS_MEASURED), "arms": arms, "load_s": load_s,
           "notes": {"a": "UEMDDRunner.score (upstream test_step, z = 1, 45 windows) + llr to host",
                     "b": "coarse_pass + zoomed_input + coarse_context + select_arms(arm) + arm_maps (map on host)"},
           "wall_s": round(time.time() - t_run, 1)}
    out_path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    chk = check_doc(json.loads(out_path.read_text(encoding="utf-8")), ids)
    print(json.dumps({"out": str(out_path.relative_to(WS)), "sha256": sha256_file(out_path), "checks": chk["checks"],
                      "wall_s": doc["wall_s"]}), flush=True)
    return 0 if chk["ok"] else 1


# --------------------------------------------------------------------------------------------------- Forge
def forge_metrics(doc: Mapping[str, Any]) -> dict[str, float]:
    m: dict[str, float] = {"parity_ok": float(doc["parity_ok"]), "wall_s": float(doc["wall_s"]),
                           "load_s": float(doc["load_s"]), "n_frames": float(len(doc["frame_ids"]))}
    for a, e in doc["arms"].items():
        for k in ("ratio_p50", "ratio_p95", "p50_a_ms", "p95_a_ms", "p50_b_ms", "p95_b_ms", "paired_diff_p50_ms",
                  "jitter_a", "jitter_b", "vram_a_peak_alloc_gib", "vram_a_peak_reserved_gib",
                  "vram_b_peak_alloc_gib", "vram_b_peak_reserved_gib", "cost_b_mean", "cost_b_max", "wall_s"):
            m[f"{a}_{k}"] = float(e[k])
    arms = list(doc["arms"].values())
    m["vram_peak_alloc_gib"] = max(max(e["vram_a_peak_alloc_gib"], e["vram_b_peak_alloc_gib"]) for e in arms)
    m["vram_peak_reserved_gib"] = max(max(e["vram_a_peak_reserved_gib"], e["vram_b_peak_reserved_gib"]) for e in arms)
    return m


def per_frame_rows(doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for i, iid in enumerate(doc["frame_ids"]):
        row: dict[str, Any] = {"image_id": iid}
        for a, e in doc["arms"].items():
            row |= {f"lat_a_ms_{a}": e["samples_a_ms"][i], f"lat_b_ms_{a}": e["samples_b_ms"][i],
                    f"cost_b_{a}": e["cost_b"][i]}
        rows.append(row)
    return rows


def _check_prov(prov: Any) -> None:
    require_clean(prov.git_dirty, "upload")
    if prov.manifest_sha256 != ARMS.MANIFEST_SHA256:
        raise RuntimeError(f"manifest sha mismatch: provenance {prov.manifest_sha256}")


def forge_upload(doc: Mapping[str, Any], doc_path: Path, prov: Any, *, task: str, agent: str, mode: str,
                 run_dir: Path | None = None) -> tuple[str | None, str | None]:
    from roadobs.tracking import ForgeRun

    _check_prov(prov)
    require_clean(doc["worker_git_dirty"], "worker")
    if doc["manifest_sha256"] != ARMS.MANIFEST_SHA256:
        raise RuntimeError(f"manifest sha mismatch: worker {doc['manifest_sha256']}")
    metrics = forge_metrics(doc)
    if not ARMS.blind_ok(list(metrics)):
        raise RuntimeError("outcome statistic in the ABAB summary")
    cfg = {"step": STEP, "tag": TAG, "protocol": doc["protocol"], "arm_order": doc["arm_order"],
           "worker_manifest_sha256": doc["manifest_sha256"], "worker_git_sha": doc["worker_git_sha"],
           "worker_git_dirty": doc["worker_git_dirty"], "worker_queue_job": doc["worker_queue_job"],
           "code_sha256": doc["code_sha256"], "fold": doc["fold"], "threads": doc["threads"],
           "abab_json_sha256": sha256_file(doc_path),
           "frame_ids_sha256": hashlib.sha256(json.dumps(doc["frame_ids"]).encode()).hexdigest(),
           "counts": "200/200 = the first 200 frames of the DEV-real manifest (ABAB protocol)",
           "logged": "latency, VRAM, cost and parity only (no outcome statistic)"}
    n = len(doc["frame_ids"])
    with ForgeRun(stage="debug", task_id=task, agent=agent, split=FORGE_SPLIT, prereg_id="METHOD", provenance=prov,
                  config=cfg, mode=mode, run_dir=run_dir, tags=FORGE_TAGS) as run:  # type: ignore[arg-type]
        run.log_artifact_file(doc_path, name=f"{task}-json", artifact_type="abab-latency")
        run.finalize(n_evaluated=n, n_manifest=int(PROTOCOL["n_frames"]), metrics=metrics,
                     per_image=per_frame_rows(doc))
        ids = (run.run_id, run.url)
    return ids


def forge_negative(reason: str, info: Mapping[str, float], prov: Any, *, task: str, agent: str, mode: str,
                   run_dir: Path | None = None) -> tuple[str | None, str | None]:
    """An attempt that ended without a validated ABAB JSON, tagged ``negative`` (counts 1 / 1 = this attempt)."""
    from roadobs.tracking import ForgeRun

    _check_prov(prov)
    metrics = {k: float(v) for k, v in info.items()}
    if not ARMS.blind_ok(list(metrics)):
        raise RuntimeError("outcome statistic in the negative summary")
    cfg = {"step": STEP, "tag": TAG, "attempt": "negative", "attempt_reason": reason[:500],
           "counts": "1/1 = this attempt, no latency accepted"}
    with ForgeRun(stage="debug", task_id=task, agent=agent, split=FORGE_SPLIT, prereg_id="METHOD", provenance=prov,
                  config=cfg, mode=mode, run_dir=run_dir, tags=(*FORGE_TAGS, "attempt-failed")  # type: ignore[arg-type]
                  ) as run:
        run.mark_negative(reason)
        run.finalize(n_evaluated=1, n_manifest=1, metrics=metrics)
        ids = (run.run_id, run.url)
    return ids


def job(args: argparse.Namespace) -> int:
    import g2_d1_oracle_resolution as D1

    task = f"METHOD-{STEP}-{TAG}"
    out_path, abort_path = ws_path(OUT_JSON), ws_path(ABORT_JSON)
    rc = 0
    if not args.upload_only:
        out_path.unlink(missing_ok=True)
        abort_path.unlink(missing_ok=True)
        env = {**os.environ, **THREAD_ENV}
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "worker"]
        rc = subprocess.run(cmd, cwd=str(WS), env=env).returncode

    def negative(reason: str, info: Mapping[str, float]) -> int:
        rid = forge_negative(reason, info, D1.provenance(ARMS.MANIFEST), task=task, agent=args.agent, mode=args.mode)
        print(f"[{STEP}] negative attempt logged: {rid}", flush=True)
        return rc or 1

    if not out_path.exists():
        why = "parity failed" if abort_path.exists() else "worker exited without the ABAB JSON"
        return negative(f"{why} (rc={rc})", {"worker_rc": rc, "parity_ok": 0.0 if abort_path.exists() else -1.0})
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    _raw, items = ARMS.load_manifest()
    try:
        chk = check_doc(doc, [it["image_id"] for it in items])
    except SystemExit as e:
        return negative(f"ABAB JSON refused by the analyzer format: {e}", {"worker_rc": rc})
    print(json.dumps({"checks": chk["checks"], "ratios": chk["ratios"], "sha256": sha256_file(out_path)}), flush=True)
    if not chk["ok"] or rc != 0:
        return negative(f"ABAB checks failed: {chk['checks']} (rc={rc})", {"worker_rc": rc})
    run_id, url = forge_upload(doc, out_path, D1.provenance(ARMS.MANIFEST), task=task, agent=args.agent,
                               mode=args.mode)
    print(f"[{STEP}] Logged to Forge: run_id={run_id} url={url}", flush=True)
    return 0


# --------------------------------------------------------------------------------------------------- self-test
class _ScoreStub(FU._Stub):
    """Fusion stand-in with ``score``: exhaustive ``z = 1`` through ``zoom_score`` (45 windows at the real geometry)."""

    def score(self, img: np.ndarray) -> Any:
        from roadobs.method.zoom_oracle import zoom_score

        return zoom_score(self, img, 1.0)


class _FlakyScore(ARMS._Flaky):
    def score(self, img: np.ndarray) -> Any:
        from roadobs.method.zoom_oracle import zoom_score

        return zoom_score(self, img, 1.0)


def _fake_doc(ids: Sequence[str], code: Mapping[str, str]) -> dict[str, Any]:
    """A valid ABAB JSON from real ``abab_compare`` calls on cheap CPU functions (format / plumbing test only)."""
    from roadobs import profiling as PR

    n = int(PROTOCOL["n_frames"])
    arms = {}
    for k, a in enumerate(ARMS_MEASURED):
        costs: list[int] = []

        def fa(_: Any) -> int:
            return sum(range(300))

        def fb(_: Any, c: list[int] = costs, kk: int = k) -> int:
            c.append(4 + 10 * kk)
            return sum(range(600 + 100 * kk))

        res = PR.abab_compare(fa, fb, list(range(5)), device="cpu", n_warmup=3, n_frames=n, n_repeats=1)
        arms[a] = {**arm_entry(res, costs, n), "wall_s": 0.1}
    par = [{"image_id": i, "equal": True, "arms_mismatch": [], "baseline_ok": True, "cost": {}} for i in ids[:N_PARITY]]
    return {"step": STEP, "tag": TAG, "protocol": copy.deepcopy(PROTOCOL), "manifest_sha256": ARMS.MANIFEST_SHA256,
            "frame_ids": list(ids[:n]), "fold": FOLD, "fit_json_sha256": FU.FIT_JSON_SHA256,
            "worker_git_sha": "0" * 40, "worker_git_dirty": False, "worker_queue_job": "j", "code_sha256": dict(code),
            "producer_pins_ok": True, "device": "cuda:0", "device_info": {}, "threads": {"ok": True},
            "parity": par, "parity_ok": True, "arm_order": list(ARMS_MEASURED), "arms": arms, "load_s": 1.0,
            "notes": {}, "wall_s": 2.0}


def self_test() -> dict[str, Any]:
    import faulthandler

    import torch

    import method_v01c_analyze as AN
    from roadobs import profiling as PR
    from roadobs.tracking import ContractError, Provenance

    faulthandler.dump_traceback_later(900, exit=False)
    torch.set_num_threads(4)
    checks: dict[str, bool] = {}
    info: dict[str, Any] = {}
    t_all = time.perf_counter()

    # --- pins: protocol / step / arms / manifest = the analyzer; the producer files = the analyzer's DEV-real pins ---
    real = AN.SPLITS["dev-real"]
    code = code_sha256()
    checks["protocol_eq_analyzer"] = PROTOCOL == AN.LAT_PROTOCOL and STEP == AN.LAT_STEP
    checks["arms_in_analyzer_contract"] = (set(AN.LAT_ARMS_REQUIRED) <= set(ARMS_MEASURED) <= set(AN.LAT_ARMS_ALLOWED)
                                           and list(ARMS_MEASURED[:3]) == list(AN.LAT_ARMS_REQUIRED)
                                           and set(ARMS_MEASURED) <= set(AR.DEPLOYABLE))
    checks["budget_eq"] = N_DD == AN.N_DD == W.B_BUDGET == W.N_COARSE + W.K_MAX
    checks["manifest_eq"] = (ARMS.MANIFEST_SHA256 == real["manifest_sha256"]
                             and sha256_file(ws_path(ARMS.MANIFEST)) == ARMS.MANIFEST_SHA256)
    checks["code_files_cover_producer"] = set(real["producer_sha256"]) <= set(CODE_FILES) and \
        set(ARMS.CODE_FILES) <= set(CODE_FILES)
    checks["producer_pins_eq_files"] = producer_pins_ok(code)
    checks["producer_pins_catch_change"] = not producer_pins_ok({**code, "src/roadobs/method/arms.py": "0" * 64}) and \
        not producer_pins_ok({k: v for k, v in code.items() if k != ARMS.DS_DRIVER})
    checks["threads_truth_table"] = (check_threads(THREAD_ENV, 8) and not check_threads(THREAD_ENV, 16)
                                     and not check_threads({**THREAD_ENV, "MKL_NUM_THREADS": "16"}, 8)
                                     and not check_threads({k: v for k, v in THREAD_ENV.items()
                                                            if k != "OMP_NUM_THREADS"}, 8))
    _raw, items = ARMS.load_manifest()
    ids = [it["image_id"] for it in items]
    checks["timed_frames_first_200"] = [it["image_id"] for it in timed_items(items)] == ids[:200] and len(ids) == 229

    # --- profiling.abab_compare exposes the raw samples (compatible addition) ---
    r1 = PR.abab_compare(lambda _: sum(range(200)), lambda _: sum(range(400)), [0, 1], device="cpu", n_warmup=2,
                         n_frames=7, n_repeats=1)
    checks["abab_raw_samples"] = (len(r1.samples_a_ms) == len(r1.samples_b_ms) == 1 and len(r1.samples_a_ms[0]) == 7
                                  and PR.LatencyStats.from_samples(r1.samples_a_ms[0]) == r1.a
                                  and PR.LatencyStats.from_samples(r1.samples_b_ms[0]) == r1.b
                                  and r1.ratio_p50 == r1.b.p50_ms / r1.a.p50_ms)
    checks["profiling_selftest"] = PR._selftest()["ok"] is True

    # --- B on the stand-in at the real geometry == the driver's process_frame, per measured arm; A = 45 windows ---
    params = FU.load_params(FOLD)
    s_c, road, gt = AR._synthetic(0)
    H, Wd = W.H_IMG, W.W_IMG
    lbl = np.full((H, Wd), 255, np.uint8)
    lbl[road | gt] = 0
    lbl[gt] = 1
    img = np.full((H, Wd, 3), 128, dtype=np.uint8)
    img[gt] = 250
    rs = _ScoreStub(window=W.WINDOW, stride=W.STRIDE)
    t0 = time.perf_counter()
    par = parity_frame(rs, img, lbl, params, ARMS_MEASURED, image_id="syn", seq_id="s")
    info["parity_frame_s"] = round(time.perf_counter() - t0, 1)
    info["parity_cost"] = par["cost"]
    checks["parity_stub_equal"] = par["equal"] and par["baseline_ok"] and not par["arms_mismatch"]
    checks["parity_costs_in_budget"] = all(0 < c <= N_DD for c in par["cost"].values()) and \
        par["cost"]["uniform_K41"] == 44
    checks["baseline_45_windows"] = rs.score(img).n_windows == N_DD
    # negative witnesses: another fold's calibration in B only; a non-deterministic forward
    other = FU.load_params("munster")
    orig = deploy_arm
    g = globals()
    try:
        g["deploy_arm"] = lambda r, i, p, a: orig(r, i, other, a)
        par_fold = parity_frame(rs, img, lbl, params, ("voi_K18", "band"), image_id="syn", seq_id="s")
    finally:
        g["deploy_arm"] = orig
    checks["parity_catches_other_fold"] = not par_fold["equal"] and len(par_fold["arms_mismatch"]) >= 1

    def _ulp(r: Any, i: np.ndarray, p: FU.MethodParams, a: str) -> tuple[FU.ArmMap, list[tuple[int, ...]]]:
        m0, rects0 = orig(r, i, p, a)          # same windows and cost, the fused map 1 ulp off
        return FU.ArmMap(g=np.nextafter(m0.g, np.inf), fine=m0.fine, n_fine_windows=m0.n_fine_windows,
                         cost=m0.cost), rects0

    try:
        g["deploy_arm"] = _ulp
        par_ulp = parity_frame(rs, img, lbl, params, ("band",), image_id="syn", seq_id="s")
    finally:
        g["deploy_arm"] = orig
    checks["parity_catches_1ulp_same_windows"] = not par_ulp["equal"] and par_ulp["arms_mismatch"] == ["band"]
    fl = _FlakyScore(window=W.WINDOW, stride=W.STRIDE)
    par_fl = parity_frame(fl, img, lbl, params, ("voi_K18",), image_id="syn", seq_id="s")
    checks["parity_catches_nondeterminism"] = not par_fl["equal"] and par_fl["arms_mismatch"] == ["voi_K18"]

    # --- measure_arm plumbing on the stand-in (2 + 2 pairs), the candidate keeps the cost of every call ---
    t0 = time.perf_counter()
    ma = measure_arm(rs, params, "band", [img, img], device="cpu", n_warmup=1, n_frames=2)
    info["measure_band_s"] = round(time.perf_counter() - t0, 1)
    checks["measure_arm_plumbing"] = (len(ma["samples_a_ms"]) == len(ma["samples_b_ms"]) == len(ma["cost_b"]) == 2
                                      and ma["n_calls_b"] == 3 and ma["cost_b"][0] == par["cost"]["band"]
                                      and min(ma["samples_a_ms"] + ma["samples_b_ms"]) > 0
                                      and math.isclose(ma["ratio_p50"], ma["p50_b_ms"] / ma["p50_a_ms"]))
    checks["arm_entry_needs_one_repeat"] = ARMS._raises(
        lambda: arm_entry(PR.abab_compare(lambda _: 0, lambda _: 0, [0], device="cpu", n_warmup=0, n_frames=2,
                                          n_repeats=2), [4] * 4, 2), ValueError)

    # --- the JSON: accepted by the analyzer's validate_latency + the checks here; refusals ---
    t0 = time.perf_counter()
    doc = _fake_doc(ids, code)
    info["fake_doc_s"] = round(time.perf_counter() - t0, 1)
    rt = json.loads(json.dumps(doc, indent=1))
    ok = check_doc(rt, ids)
    checks["doc_accepted_by_analyzer"] = ok["ok"] and set(ok["ratios"]) == set(ARMS_MEASURED)

    def refused(mut: Callable[[dict[str, Any]], None]) -> bool:
        d = copy.deepcopy(rt)
        mut(d)
        try:
            return not check_doc(d, ids)["ok"]
        except SystemExit:
            return True

    def _p50(d: dict[str, Any]) -> None:
        d["arms"]["voi_K41"]["p50_b_ms"] *= 0.9

    muts: dict[str, Callable[[dict[str, Any]], None]] = {
        "dirty": lambda d: d.update(worker_git_dirty=True),
        "warmup": lambda d: d["protocol"].update(n_warmup=29),
        "frames_order": lambda d: d.update(frame_ids=d["frame_ids"][::-1]),
        "p50_stated": _p50,
        "parity_false": lambda d: d["parity"][0].update(equal=False),
        "parity_missing": lambda d: d.update(parity=d["parity"][:1]),
        "cost_over_budget": lambda d: d["arms"]["band"]["cost_b"].__setitem__(5, 46),
        "arm_missing": lambda d: d["arms"].pop("uniform_K41"),
        "threads": lambda d: d.update(threads={"ok": False}),
        "arm_module": lambda d: d["code_sha256"].update({"src/roadobs/method/fusion.py": "0" * 64}),
        "driver": lambda d: d["code_sha256"].update({ARMS.DS_DRIVER: "0" * 64}),
        "cpu_device": lambda d: d.update(device="cpu"),
    }
    caught = {k: refused(f) for k, f in muts.items()}
    info["doc_mutations_caught"] = caught
    checks["doc_mutations_caught"] = all(caught.values())

    # --- Forge upload / negative end to end (ForgeRun disabled) + guards; the summary is blind ---
    prov = Provenance(git_sha="0" * 40, git_dirty=False, ckpt_sha256="c" * 64, manifest_sha256=ARMS.MANIFEST_SHA256,
                      eval_sha="e" * 64, hashes_verified=True)
    dirty_prov = Provenance(**{**prov.as_config(), "git_dirty": True, "hash_problems": ()})
    m = forge_metrics(rt)
    info["summary_keys"] = len(m)
    checks["blind_summary"] = ARMS.blind_ok(list(m)) and all(math.isfinite(v) for v in m.values())
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        dp = tdp / "abab.json"
        dp.write_text(json.dumps(rt, indent=1) + "\n", encoding="utf-8")

        def _run(fn: Callable[[], Any]) -> str:
            try:
                fn()
                return "ok"
            except ContractError as e:
                info.setdefault("contract_errors", []).append(str(e)[:200])
                return "contract"
            except RuntimeError:
                return "guard"

        def up(d: Mapping[str, Any], pv: Any) -> str:
            return _run(lambda: forge_upload(d, dp, pv, task="selftest", agent="claude", mode="disabled",
                                             run_dir=tdp / "wb"))

        checks["forge_upload_end_to_end"] = up(rt, prov) == "ok" and len(per_frame_rows(rt)) == 200
        checks["forge_guards"] = (up({**rt, "worker_git_dirty": True}, prov) == "guard"
                                  and up({**rt, "manifest_sha256": "x" * 64}, prov) == "guard"
                                  and up(rt, dirty_prov) == "guard")
        checks["forge_negative_end_to_end"] = (
            _run(lambda: forge_negative("parity failed (rc=2)", {"worker_rc": 2.0, "parity_ok": 0.0}, prov,
                                        task="selftest-neg", agent="claude", mode="disabled",
                                        run_dir=tdp / "wbn")) == "ok"
            and _run(lambda: forge_negative("x", {"worker_rc": 1.0}, dirty_prov, task="t", agent="claude",
                                            mode="disabled", run_dir=tdp / "wbn2")) == "guard"
            and _run(lambda: forge_negative("x", {"f1_mean": 0.5}, prov, task="t", agent="claude", mode="disabled",
                                            run_dir=tdp / "wbn3")) == "guard")
    est = sum((PROTOCOL["n_warmup"] + PROTOCOL["n_frames"]) * SEC_PER_PAIR_EST[a] for a in ARMS_MEASURED) / 3600
    info["est_hours"] = round(est, 2)
    info["total_s"] = round(time.perf_counter() - t_all, 1)
    faulthandler.cancel_dump_traceback_later()
    checks = {k: bool(v) for k, v in checks.items()}
    return {"ok": all(checks.values()), "n_pass": int(sum(checks.values())), "n_checks": len(checks),
            "checks": checks, "info": info}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("job")
    p.add_argument("--agent", default="claude")
    p.add_argument("--mode", default="online", choices=("online", "offline"))     # never 'disabled'
    p.add_argument("--upload-only", action="store_true")
    sub.add_parser("worker")
    sub.add_parser("self-test")
    args = ap.parse_args()
    if args.cmd == "self-test":
        res = self_test()
        print(json.dumps(res, indent=1, default=float))
        return 0 if res["ok"] else 1
    if args.cmd == "worker":
        return worker(args)
    return job(args)


if __name__ == "__main__":
    sys.exit(main())
