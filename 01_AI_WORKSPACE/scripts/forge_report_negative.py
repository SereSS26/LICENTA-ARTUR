#!/usr/bin/env python3
"""Report failed / OOM GPU work to CoreWeave Forge as ``negative`` runs (AGENTS.md §3.5; audit #59 corr. 3).

Each record becomes one ``stage=debug`` Forge run (no eval metrics exist) tagged ``negative`` (+ ``oom``) through the
ForgeRun exception path (``mark_negative`` + ``finish(exit_code=1)``), with the failed job's identity under
``failed_*`` config keys (never provenance-reserved names): queue job, worker git sha, exit code, GPU seconds lost,
the error line and the SHA-256 of the evidence file (queue log or profiler JSON).

Usage (CPU only, clean tree):  .venv/bin/python -B scripts/forge_report_negative.py [--mode online|disabled]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))

MSDA_REASON = ("msda_guard saw no MSDeformAttn call: patch did not bind to the live model. Root cause (iter #59): "
               "UEM D-D = DINOv2 + linear heads, no MSDeformAttn module in the checkpoint (267 tensors, 0 "
               "sampling_offsets); the iter-#58 guard required >= 1 call and aborted after all frames. Fixed in "
               "9c18bea (module count on the loaded model, checked after frame 1).")


# iter-#60 negative runs (provenance v1: no ckpt_sha256, OOM record listed one split) superseded by provenance v2
SUPERSEDES: dict[str, str] = {"NEG-V2-03-uem-devsynth60-bf16-msdacount": "rf1howpo",
                              "NEG-V2-03-uem-devsynth60-bf16-msdafp32": "ebwwbesi",
                              "NEG-V2-03-uem-devsynth60-fp32-msdacount": "huhzfyyo",
                              "NEG-V2-03-uem-ra60-bf16-msda32": "byx7t1jk",
                              "NEG-V2-08-a-profile-wb45-sdpa-fp32": "41p804lj"}


class OutOfMemoryError(RuntimeError):  # name matched by tracking._is_oom -> tag ``oom``
    pass


class NegativeReport(RuntimeError):
    pass


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def records(ws: Path = WS) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for res in sorted((ws / "queue/failed").glob("P1-20261223T202028Z-claude-V2-03-uem-*.result.json")):
        r = json.loads(res.read_text(encoding="utf-8"))
        log = Path(r["log"])
        job_yaml = res.with_name(res.name.replace(".result.json", ".yaml"))
        cmd = job_yaml.read_text(encoding="utf-8").splitlines()
        man = next(cmd[i + 1].strip("- '\"") for i, ln in enumerate(cmd) if ln.strip() == "- --manifest")
        out.append({"task_id": f"NEG-{r['task']}", "manifest": man, "oom": False, "reason": MSDA_REASON,
                    "config": {"failed_job": r["job"], "failed_worker_git_sha": r["git_sha"],
                               "failed_exit_code": r["exit_code"], "failed_gpu_seconds": r["duration_s"],
                               "failed_error": "RuntimeError: msda_guard saw no MSDeformAttn call",
                               "failed_evidence": str(log.relative_to(ws)), "failed_evidence_sha256": _sha(log),
                               "failed_fix_commit": "9c18bea",
                               "failed_supersedes_run": SUPERSEDES.get(f"NEG-{r['task']}"),
                               "failed_frames_scope": "all manifest frames scored, guard aborted after the last frame"}})
    prof = ws / "results/debug/profile_uem_fast.json"
    d = json.loads(prof.read_text(encoding="utf-8"))
    hit: list[dict[str, Any]] = []

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            if o.get("name") == "wb45_sdpa_fp32":
                hit.append(o)
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(d)
    if len(hit) != 1 or hit[0].get("status") != "oom":
        raise SystemExit(f"expected exactly one OOM record wb45_sdpa_fp32, got {hit}")
    h = hit[0]
    # audit #60 corr. 4: the profiler job covered BOTH EXPLORE splits (first 3 RA-60 + first 2 DEV-synth frames,
    # profiling/profile_uem_fast.py::_frames); the wb45 mode OOMed at its warm-up on frames[0] (RA-60), so no
    # DEV-synth frame was reached in that mode. Both manifests (+ frame ids) are recorded.
    prof_splits = []
    for rel, n in (("manifests/road_anomaly_60.json", 3), ("manifests/dev_synth_v1.json", 2)):
        mj = json.loads((ws / rel).read_text(encoding="utf-8"))
        prof_splits.append({"split": mj["split"], "manifest": rel, "manifest_sha256": _sha(ws / rel),
                            "frame_ids": [it["image_id"] for it in mj["items"][:n]]})
    if [x["split"] for x in prof_splits] != d.get("splits"):
        raise SystemExit(f"profiler splits {d.get('splits')} != {[x['split'] for x in prof_splits]}")
    out.append({"task_id": "NEG-V2-08-a-profile-wb45-sdpa-fp32", "manifest": "manifests/road_anomaly_60.json",
                "oom": True, "reason": f"profiler mode wb45_sdpa_fp32 (45 windows/batch, SDPA, fp32): {h['error']}",
                "config": {"failed_job": d.get("queue_job"), "failed_worker_git_sha": d.get("git_sha"),
                           "failed_splits": prof_splits,
                           "failed_oom_at": f"warm-up on frames[0] = {prof_splits[0]['split']}:"
                                            f"{prof_splits[0]['frame_ids'][0]} (DEV-synth frames not reached)",
                           "failed_supersedes_run": SUPERSEDES.get("NEG-V2-08-a-profile-wb45-sdpa-fp32"),
                           "failed_mode": {k: h.get(k) for k in ("name", "k", "attn", "prec", "n_sdpa")},
                           "failed_vram_fraction": d.get("vram_fraction"),
                           "failed_error": h["error"][:300], "failed_evidence": str(prof.relative_to(ws)),
                           "failed_evidence_sha256": _sha(prof)}})
    return out


def uem_ckpts() -> dict[str, Path]:
    """All five failures ran the UEM D-D runner -> its three checkpoints (same names as diag_v2_01.uem_ckpts)."""
    from roadobs.inference.uem_dd import CKPT_DIR, DINO_PTH
    return {"uem_d_d": CKPT_DIR / "d_d.ckpt", "uem_linear_segmentor": CKPT_DIR / "linear-segmentor.ckpt",
            "uem_dinov2_vitb14_reg4": DINO_PTH}


def report(rec: dict[str, Any], mode: str, run_dir: Path | None = None) -> str | None:
    from roadobs.tracking import ForgeRun, collect_provenance

    manifest = WS / rec["manifest"]
    split = json.loads(manifest.read_text(encoding="utf-8"))["split"]
    kw: dict[str, Any] = {"run_dir": run_dir} if run_dir is not None else {}
    run_id = None
    try:
        with ForgeRun(stage="debug", task_id=rec["task_id"], agent="claude", split=split, prereg_id="PREREG_V2",
                      provenance=collect_provenance(ckpt_paths=uem_ckpts(), manifest_path=manifest),
                      config=rec["config"], mode=mode,
                      tags=("group:V2-negative-reports", "negative", "provenance:v2",
                            *(("oom",) if rec["oom"] else ())), **kw) as run:
            run_id = run.run_id
            print(f"[forge_report_negative] {rec['task_id']}: run_id={run_id} url={run.url}", flush=True)
            raise (OutOfMemoryError if rec["oom"] else NegativeReport)(rec["reason"])
    except (OutOfMemoryError, NegativeReport):
        pass
    return run_id


def _self_test() -> int:
    recs = records()
    ok = {"n_records": len(recs) == 5, "one_oom": sum(r["oom"] for r in recs) == 1,
          "no_reserved_keys": all(all(k.startswith("failed_") for k in r["config"]) for r in recs),
          "oom_both_splits": [x["split"] for x in recs[-1]["config"]["failed_splits"]] == ["RA-classic-60", "DEV-synth-v1"],
          "supersedes_all": all(r["config"]["failed_supersedes_run"] for r in recs),
          "ckpts_exist": all(p.is_file() for p in uem_ckpts().values())}
    with tempfile.TemporaryDirectory() as td:
        ok["upload_path_disabled"] = report(recs[-1], "disabled", Path(td)) is not None
    good = all(ok.values())
    print(json.dumps({"forge_report_negative_self_test": "PASS" if good else "FAIL", **ok}))
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return _self_test()
    ids = {r["task_id"]: report(r, a.mode) for r in records()}
    print(json.dumps({"negative_runs": ids}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
