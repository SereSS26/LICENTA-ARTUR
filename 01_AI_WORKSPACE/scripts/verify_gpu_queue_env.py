"""G0-08 verification: queue jobs can allocate CUDA memory WITHOUT a per-job env override (run ONLY via the queue).

Background (coord/HANDOFF/2026-12-14-claude-iter3.md, iter4.md): the systemd unit of the GPU queue runner set
``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True``; on the H200-17C vGPU every queue job then died at its first
CUDA allocation with ``CUDA driver error: operation not supported`` (isolated A/B: jobs 2 vs 3 of G0-07a).
Fix (iter #5): the unit pins ``expandable_segments:False``.

Pre-registered criteria (written BEFORE the run; the exit code depends ONLY on the gates E0-E3):
  E0  the runner process (our parent) has PYTORCH_CUDA_ALLOC_CONF == "expandable_segments:False";
  E1  this job's spec (queue/running/<job>.yaml) sets NO PYTORCH_CUDA_ALLOC_CONF, and the value inherited by
      this process equals the runner's (so E2 is due to the unit, not to a per-job workaround);
  E2  in-process CUDA works with the inherited env: the exact call that failed in job 2
      (``torch.as_tensor([(6, 4), (3, 2)]).cuda()``), then a 1 GiB allocation + bf16 matmul, all finite,
      under the queue's VRAM cap (``apply_vram_budget``);
  E3  the unit file in the repo pins exactly "expandable_segments:False" (sha256 recorded).
Diagnostic only (NOT a gate): D1 negative control = the job-2 call in a child process with
``expandable_segments:True``. Expected to still fail with "operation not supported" (shows the env var is the
cause on this driver); if it now succeeds, the record says so and the fix is merely harmless.
The child runs strictly BEFORE this process touches CUDA -> never two CUDA contexts at once (AGENTS.md §3.4).

Only the single key PYTORCH_CUDA_ALLOC_CONF is ever read from /proc/<pid>/environ (no other env is recorded).

    python scripts/gpu_queue_runner.py submit --prio P2 --agent claude --task G0-08-env-verify --prereg-id G0 \
        --timeout-min 5 --env PYTHONPATH=src -- .venv/bin/python -B scripts/verify_gpu_queue_env.py
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
WS = Path(__file__).resolve().parents[1]
OUT = WS / "results/g0/gpu_queue_env_verify.json"
UNIT = WS / "scripts/systemd/artur1-gpuqueue.service"
KEY = "PYTORCH_CUDA_ALLOC_CONF"
EXPECTED = "expandable_segments:False"
NEG_CODE = "import torch; torch.as_tensor([(6, 4), (3, 2)], dtype=torch.long).cuda(); torch.cuda.synchronize()"


def proc_env_value(pid: int, key: str) -> str | None:
    """Return only ``key`` from /proc/<pid>/environ (None if unset)."""
    for item in (Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")):
        k, sep, v = item.partition(b"=")
        if sep and k.decode() == key:
            return v.decode()
    return None


def unit_value(path: Path) -> list[str]:
    return [ln.split("=", 2)[2] for ln in path.read_text().splitlines()
            if ln.strip().startswith(f"Environment={KEY}=")]


def main() -> int:
    import yaml

    rec: dict = {"job_id": os.environ.get("ROADOBS_JOB_ID"), "git_sha": os.environ.get("ROADOBS_GIT_SHA"),
                 "git_dirty": os.environ.get("ROADOBS_GIT_DIRTY"), "prio": os.environ.get("ROADOBS_PRIO"),
                 "utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    gates: dict[str, bool] = {}

    # E0: runner (parent) env
    ppid = os.getppid()
    runner_val = proc_env_value(ppid, KEY)
    runner_cmd = Path(f"/proc/{ppid}/cmdline").read_bytes().split(b"\0")
    rec["E0"] = {"runner_pid": ppid, "runner_is_queue_runner": any(b"gpu_queue_runner.py" in c for c in runner_cmd),
                 "runner_value": runner_val}
    gates["E0"] = rec["E0"]["runner_is_queue_runner"] and runner_val == EXPECTED

    # E1: no per-job override, inherited == runner
    job_yaml = WS / "queue/running" / f"{rec['job_id']}.yaml"
    spec_env = (yaml.safe_load(job_yaml.read_text()).get("env") or {}) if job_yaml.is_file() else None
    inherited = os.environ.get(KEY)
    rec["E1"] = {"job_yaml": str(job_yaml.relative_to(WS)), "job_yaml_found": spec_env is not None,
                 "job_env_keys": sorted(spec_env) if spec_env is not None else None, "inherited_value": inherited}
    gates["E1"] = spec_env is not None and KEY not in spec_env and inherited == runner_val

    # E3: unit file pins the fix
    vals = unit_value(UNIT)
    rec["E3"] = {"unit": str(UNIT.relative_to(WS)), "unit_sha256": hashlib.sha256(UNIT.read_bytes()).hexdigest(),
                 "unit_values": vals}
    gates["E3"] = vals == [EXPECTED]

    # D1: negative control in a child, BEFORE this process initialises CUDA
    t0 = time.time()
    neg = subprocess.run([sys.executable, "-I", "-B", "-c", NEG_CODE], capture_output=True, text=True, timeout=120,
                         env={**os.environ, KEY: "expandable_segments:True"})
    tail = (neg.stderr or "").strip().splitlines()[-1:] or [""]
    rec["D1_negative_control"] = {"value": "expandable_segments:True", "exit_code": neg.returncode,
                                  "last_stderr_line": tail[0][-300:], "duration_s": round(time.time() - t0, 2),
                                  "reproduces_failure": neg.returncode != 0 and "operation not supported" in neg.stderr}

    # E2: in-process CUDA with the inherited env
    import torch

    sys.path.insert(0, str(WS / "src"))
    from roadobs.profiling import apply_vram_budget

    e2: dict = {"cuda_initialized_before": torch.cuda.is_initialized()}
    try:
        frac = apply_vram_budget("cuda")
        shapes = torch.as_tensor([(6, 4), (3, 2)], dtype=torch.long).cuda()   # the call that failed in job 2
        torch.cuda.synchronize()
        big = torch.empty(512 * 1024 * 1024, dtype=torch.bfloat16, device="cuda")  # 1 GiB
        big.normal_()
        a = big[: 4096 * 4096].view(4096, 4096)
        c = a @ a.T
        torch.cuda.synchronize()
        finite = bool(torch.isfinite(c).all().item())
        e2.update(ok=True, mem_fraction=frac, shapes_sum=int(shapes.sum().item()), matmul_finite=finite,
                  max_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                  max_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3),
                  device=torch.cuda.get_device_name(0), torch=torch.__version__)
        del big, a, c
        torch.cuda.empty_cache()
        gates["E2"] = finite and int(shapes.sum().item()) == 15
    except RuntimeError as exc:  # record the failure instead of crashing without a JSON
        e2.update(ok=False, error=str(exc)[-300:])
        gates["E2"] = False
    rec["E2"] = e2

    rec["gates"] = gates
    rec["all_ok"] = all(gates.values())
    rec["utc_end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2))
    return 0 if rec["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
