#!/usr/bin/env python3
"""Single GPU executor (AGENTS.md §3.4): never two GPU processes at the same time.

Queue layout (``queue/``)::

    pending/<P0|P1|P2>-<UTC ts YYYYmmddTHHMMSSZ>-<agent>-<task>.yaml   submitted jobs
    running/<job>.yaml (+ <job>.heartbeat.json)                         at most ONE job
    done/<job>.yaml + <job>.result.json                                 exit code 0
    failed/<job>.yaml + <job>.result.json                               non-zero / refused / stale / timeout
    logs/<job>.attempt<k>.log                                           stdout+stderr of the child
    .runner.lock                                                        fcntl.flock of the single runner

Job file (YAML; ``cmd`` is an argv list, never a shell string)::

    prereg_id: G0                     # mandatory (refused otherwise)
    agent: claude
    task: g0-forward-20
    cmd: [".venv/bin/python", "-m", "roadobs.tracking", "smoke"]
    cwd: .                            # optional, relative to the workspace root
    env: {PYTHONPATH: src}            # optional, NO secrets (wandb reads ~/.netrc)
    timeout_min: 120                  # optional (default P0/P1: 720; P2 capped at 20)

Guarantees
----------
* one runner: ``fcntl.flock(queue/.runner.lock, LOCK_EX | LOCK_NB)``; second runner exits 3;
* claim via atomic ``os.rename(pending -> running)``; jobs run strictly sequentially,
  ordered by priority (P0 gate > P1 experiment > P2 debug) then timestamp;
* heartbeat every 30 s; a running job whose heartbeat is older than 5 min (dead runner)
  is moved to ``failed/`` and re-queued at most once (``attempt`` 1 -> 2);
* clean git tree required (``git status --porcelain`` empty); ``--allow-dirty-debug``
  relaxes this for **P2 only**; P2 jobs also get ``ROADOBS_CUDA_MEM_FRACTION=0.2``;
* ``scripts/verify_hashes.py verify`` runs before each job once the G0 freeze exists;
* foreign CUDA compute processes (``nvidia-smi``) block job start until they exit
  (resident display processes in ``RESIDENT_GPU_PROCESSES`` are ignored).

CLI::

    python scripts/gpu_queue_runner.py submit --prio P1 --agent claude --task foo --prereg-id G0 \
        [--timeout-min 60] [--env PYTHONPATH=src] -- .venv/bin/python -m roadobs.tracking smoke
    python scripts/gpu_queue_runner.py run [--once] [--allow-dirty-debug]
    python scripts/gpu_queue_runner.py status
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Final

import yaml

WORKSPACE_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
HEARTBEAT_S: Final[float] = 30.0
STALE_S: Final[float] = 5 * 60.0
MAX_ATTEMPTS: Final[int] = 2                    # original + at most one retry
POLL_S: Final[float] = 10.0
KILL_GRACE_S: Final[float] = 30.0
DEFAULT_TIMEOUT_MIN: Final[dict[str, float]] = {"P0": 720.0, "P1": 720.0, "P2": 20.0}
P2_MAX_TIMEOUT_MIN: Final[float] = 20.0
P2_MEM_FRACTION: Final[str] = "0.2"
PRIO_RANK: Final[dict[str, int]] = {"P0": 0, "P1": 1, "P2": 2}
JOB_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<prio>P[012])-(?P<ts>\d{8}T\d{6}Z)-(?P<agent>[a-z0-9]+)-(?P<task>[A-Za-z0-9._-]+)\.yaml$")
SUBDIRS: Final[tuple[str, ...]] = ("pending", "running", "done", "failed", "logs")
_SECRET_ENV_RE: Final[re.Pattern[str]] = re.compile(r"(API_KEY|TOKEN|SECRET|PASSWORD|NETRC)", re.I)
# Permanent display-stack processes on the vGPU that the GPU guard must not wait for (exact basename).
RESIDENT_GPU_PROCESSES: Final[frozenset[str]] = frozenset({"gnome-remote-desktop-daemon"})


def utcnow() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%SZ")


def log(msg: str) -> None:
    print(f"[gpu-queue {utcnow()}] {msg}", flush=True)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------
# Job model
# --------------------------------------------------------------------------------------
@dataclass(slots=True)
class Job:
    path: Path
    prio: str
    ts: str
    agent: str
    task: str
    spec: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def stem(self) -> str:
        return self.path.name.removesuffix(".yaml")

    @property
    def attempt(self) -> int:
        return int(self.spec.get("attempt", 1))

    def sort_key(self) -> tuple[int, str, str]:
        return PRIO_RANK[self.prio], self.ts, self.name

    @classmethod
    def from_path(cls, path: Path) -> Job | None:
        m = JOB_RE.match(path.name)
        if m is None:
            return None
        return cls(path=path, prio=m["prio"], ts=m["ts"], agent=m["agent"], task=m["task"])


class JobRejected(Exception):
    """Job is invalid or not allowed to run now (moved to failed/, never retried)."""


def load_spec(job: Job) -> dict[str, Any]:
    try:
        spec = yaml.safe_load(job.path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise JobRejected(f"unreadable job file: {e}") from e
    if not isinstance(spec, dict):
        raise JobRejected("job file must be a YAML mapping")
    if not str(spec.get("prereg_id", "")).strip():
        raise JobRejected("missing prereg_id")
    cmd = spec.get("cmd")
    if not (isinstance(cmd, list) and cmd and all(isinstance(c, str) for c in cmd)):
        raise JobRejected("cmd must be a non-empty list of strings (no shell strings)")
    env = spec.get("env", {}) or {}
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, (str, int, float))
                                            for k, v in env.items()):
        raise JobRejected("env must be a mapping of str -> scalar")
    secret_keys = [k for k in env if _SECRET_ENV_RE.search(k)]
    if secret_keys:
        raise JobRejected(f"secrets are not allowed in job env: {secret_keys} (use ~/.netrc)")
    return spec


# --------------------------------------------------------------------------------------
# Environment checks
# --------------------------------------------------------------------------------------
def git_state(repo: Path) -> tuple[str, bool]:
    try:
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True, timeout=30).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True,
                               check=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "nogit", True
    return sha, bool(dirty)


def verify_immutable(repo: Path) -> tuple[bool, str]:
    """Run scripts/verify_hashes.py once the G0 freeze exists; pre-freeze => allowed with a warning."""
    if not (repo / "manifests" / "immutable_hashes.json").is_file():
        return True, "pre-freeze: manifests/immutable_hashes.json absent (hash check skipped)"
    script = repo / "scripts" / "verify_hashes.py"
    r = subprocess.run([sys.executable, "-I", str(script), "--workspace", str(repo), "verify"],
                       capture_output=True, text=True, timeout=600)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def foreign_gpu_processes(own_pids: set[int],
                          resident: frozenset[str] = RESIDENT_GPU_PROCESSES) -> list[str]:
    """CUDA compute processes not started by this runner.

    Resident display-stack processes (exact executable basename in ``resident``) are ignored:
    on server-cp05 the vGPU always hosts several ``gnome-remote-desktop-daemon`` instances
    (~557 MiB each), which ``nvidia-smi --query-compute-apps`` lists as compute apps. They are
    permanent, so treating them as foreign would block every job forever; their VRAM is already
    accounted for by the 14.0 GiB budget (AGENTS.md §1.3).
    """
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    procs: list[str] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        pid_s = parts[0]
        name = os.path.basename(parts[1]) if len(parts) > 1 else ""
        if name in resident:
            continue
        if pid_s.isdigit() and int(pid_s) not in own_pids:
            procs.append(line.strip())
    return procs


# --------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------
class Runner:
    def __init__(self, queue_dir: Path, repo: Path, allow_dirty_debug: bool, gpu_guard: bool) -> None:
        self.q = queue_dir
        self.repo = repo
        self.allow_dirty_debug = allow_dirty_debug
        self.gpu_guard = gpu_guard
        self._lock_fh: IO[str] | None = None
        self._stop = threading.Event()
        self._child: subprocess.Popen[bytes] | None = None
        for sub in SUBDIRS:
            (self.q / sub).mkdir(parents=True, exist_ok=True)

    # -- locking -------------------------------------------------------------------
    def acquire_lock(self) -> bool:
        fh = open(self.q / ".runner.lock", "a+", encoding="utf-8")  # noqa: SIM115 - held for process lifetime
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.close()
            return False
        fh.seek(0)
        fh.truncate()
        fh.write(f"pid={os.getpid()} since={utcnow()}\n")
        fh.flush()
        self._lock_fh = fh
        return True

    # -- moves ---------------------------------------------------------------------
    def _finish(self, job_path: Path, dest: str, result: dict[str, Any]) -> None:
        target = self.q / dest / job_path.name
        os.rename(job_path, target)  # atomic within the same filesystem
        write_json_atomic(target.with_name(target.name.removesuffix(".yaml") + ".result.json"), result)
        hb = self.q / "running" / (job_path.name.removesuffix(".yaml") + ".heartbeat.json")
        hb.unlink(missing_ok=True)
        log(f"{job_path.name} -> {dest}/ ({result.get('reason', result.get('exit_code'))})")

    def _requeue(self, failed_job: Path, spec: dict[str, Any], reason: str) -> None:
        m = JOB_RE.match(failed_job.name)
        assert m is not None
        retry_spec = {**spec, "attempt": int(spec.get("attempt", 1)) + 1, "retry_of": failed_job.name,
                      "retry_reason": reason}
        new = self.q / "pending" / f"{m['prio']}-{utcnow()}-{m['agent']}-{m['task']}.yaml"
        tmp = new.with_name("." + new.name + ".tmp")
        tmp.write_text(yaml.safe_dump(retry_spec, sort_keys=False), encoding="utf-8")
        os.rename(tmp, new)
        log(f"re-queued {failed_job.name} as {new.name} (attempt {retry_spec['attempt']})")

    # -- stale recovery --------------------------------------------------------------
    def recover_stale(self) -> int:
        """Handle jobs left in running/ by a dead runner (we hold the lock, so none are ours).

        Heartbeat older than 5 min -> kill the orphaned child process group (it may still be on
        the GPU), move the job to failed/ and re-queue it at most once. Returns the number of
        orphans still pending (fresh heartbeat); while > 0 no new job is started.
        """
        now = time.time()
        waiting = 0
        for p in sorted((self.q / "running").glob("*.yaml")):
            hb = self.q / "running" / (p.name.removesuffix(".yaml") + ".heartbeat.json")
            last = hb.stat().st_mtime if hb.exists() else p.stat().st_mtime
            if now - last < STALE_S:
                waiting += 1
                continue
            killed = _kill_orphan(hb)
            try:
                spec = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                spec = {}
            spec = spec if isinstance(spec, dict) else {}
            reason = f"stale: no heartbeat for {int(now - last)} s (runner died)" + (
                f"; killed orphan pgid {killed}" if killed else "")
            self._finish(p, "failed", {"reason": reason, "attempt": int(spec.get("attempt", 1)),
                                       "finished_utc": utcnow()})
            if spec.get("cmd") and int(spec.get("attempt", 1)) < MAX_ATTEMPTS:
                self._requeue(self.q / "failed" / p.name, spec, reason)
        return waiting

    # -- selection -------------------------------------------------------------------
    def next_job(self) -> Job | None:
        jobs: list[Job] = []
        for p in (self.q / "pending").iterdir():
            if p.name.startswith("."):
                continue
            job = Job.from_path(p)
            if job is None:
                if p.suffix == ".yaml":
                    self._finish(p, "failed", {"reason": "bad job file name", "finished_utc": utcnow()})
                continue
            jobs.append(job)
        return min(jobs, key=Job.sort_key) if jobs else None

    # -- execution -------------------------------------------------------------------
    def _heartbeat(self, hb_path: Path, job: Job, started: float, stop: threading.Event) -> None:
        while True:
            write_json_atomic(hb_path, {"runner_pid": os.getpid(),
                                        "child_pid": self._child.pid if self._child else None,
                                        "job": job.name, "attempt": job.attempt, "utc": utcnow(),
                                        "elapsed_s": round(time.time() - started, 1)})
            if stop.wait(HEARTBEAT_S):
                return

    def _kill_child(self) -> None:
        child = self._child
        if child is None or child.poll() is not None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=KILL_GRACE_S)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()

    def run_job(self, job: Job) -> None:
        running = self.q / "running" / job.name
        try:
            os.rename(job.path, running)  # atomic claim
        except FileNotFoundError:
            return
        job.path = running
        try:
            job.spec = load_spec(job)
            sha, dirty = git_state(self.repo)
            if dirty and not (self.allow_dirty_debug and job.prio == "P2"):
                raise JobRejected(f"git tree not clean (sha={sha}); commit first "
                                  "(--allow-dirty-debug relaxes this for P2 only)")
            ok, msg = verify_immutable(self.repo)
            if not ok:
                raise JobRejected(f"immutable hash verification failed: {msg[-2000:]}")
            if msg:
                log(msg)
        except JobRejected as e:
            self._finish(running, "failed", {"reason": f"refused: {e}", "attempt": job.attempt,
                                             "finished_utc": utcnow()})
            return

        timeout_min = float(job.spec.get("timeout_min", DEFAULT_TIMEOUT_MIN[job.prio]))
        if job.prio == "P2":
            timeout_min = min(timeout_min, P2_MAX_TIMEOUT_MIN)
        env = {**os.environ, **{k: str(v) for k, v in (job.spec.get("env") or {}).items()},
               "ROADOBS_JOB_ID": job.stem, "ROADOBS_PRIO": job.prio,
               "ROADOBS_PREREG_ID": str(job.spec["prereg_id"]), "ROADOBS_GIT_SHA": sha,
               "ROADOBS_GIT_DIRTY": "1" if dirty else "0"}
        if job.prio == "P2":
            env["ROADOBS_CUDA_MEM_FRACTION"] = P2_MEM_FRACTION
        cwd = (self.repo / str(job.spec.get("cwd", "."))).resolve()
        log_path = self.q / "logs" / f"{job.stem}.attempt{job.attempt}.log"
        hb_path = self.q / "running" / f"{job.stem}.heartbeat.json"
        started = time.time()
        result: dict[str, Any] = {"job": job.name, "prio": job.prio, "agent": job.agent, "task": job.task,
                                  "prereg_id": job.spec["prereg_id"], "attempt": job.attempt, "git_sha": sha,
                                  "git_dirty": dirty, "cmd": job.spec["cmd"], "cwd": str(cwd),
                                  "timeout_min": timeout_min, "log": str(log_path),
                                  "started_utc": utcnow()}
        log(f"start {job.name} (attempt {job.attempt}, timeout {timeout_min:g} min)")
        hb_stop = threading.Event()
        with open(log_path, "ab") as lf:
            try:
                self._child = subprocess.Popen(job.spec["cmd"], cwd=cwd, env=env, stdout=lf,
                                               stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as e:
                self._finish(running, "failed", {**result, "reason": f"spawn failed: {e}",
                                                 "finished_utc": utcnow()})
                return
            hb_thread = threading.Thread(target=self._heartbeat, args=(hb_path, job, started, hb_stop),
                                         daemon=True)
            hb_thread.start()
            reason: str | None = None
            try:
                exit_code = self._child.wait(timeout=timeout_min * 60.0)
            except subprocess.TimeoutExpired:
                reason = f"timeout after {timeout_min:g} min"
                self._kill_child()
                exit_code = self._child.returncode
            except BaseException:  # runner interrupted (SIGINT/SIGTERM) -> kill child, fail job
                self._kill_child()
                hb_stop.set()
                hb_thread.join()
                self._finish(running, "failed", {**result, "reason": "runner interrupted",
                                                 "exit_code": self._child.returncode, "finished_utc": utcnow()})
                self._child = None
                raise
            finally:
                hb_stop.set()
                hb_thread.join()
        self._child = None
        result.update(exit_code=exit_code, duration_s=round(time.time() - started, 1), finished_utc=utcnow())
        if reason is None and exit_code != 0:
            reason = f"exit code {exit_code}"
        if reason is not None:
            result["reason"] = reason
        self._finish(running, "done" if reason is None else "failed", result)

    # -- main loop -------------------------------------------------------------------
    def loop(self, once: bool) -> int:
        while not self._stop.is_set():
            orphans = self.recover_stale()
            if orphans:
                if once:
                    log(f"{orphans} orphaned job(s) in running/ with a fresh heartbeat; not starting new jobs")
                    return 4
                self._stop.wait(POLL_S)
                continue
            job = self.next_job()
            if job is None:
                if once:
                    return 0
                self._stop.wait(POLL_S)
                continue
            if self.gpu_guard:
                busy = foreign_gpu_processes(own_pids={os.getpid()})
                if busy:
                    log(f"GPU busy with foreign compute process(es) {busy}; waiting")
                    self._stop.wait(POLL_S)
                    continue
            self.run_job(job)
        return 0

    def request_stop(self) -> None:
        self._stop.set()


def _kill_orphan(hb_path: Path) -> int | None:
    """Kill the process group recorded in a dead runner's heartbeat. Returns the pgid if killed."""
    try:
        pid = int(json.loads(hb_path.read_text(encoding="utf-8")).get("child_pid") or 0)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if pid <= 0:
        return None
    try:
        if os.getpgid(pid) != pid:  # PID reused by an unrelated process: not our session leader
            return None
        os.killpg(pid, signal.SIGTERM)
        deadline = time.time() + KILL_GRACE_S
        while time.time() < deadline:
            os.killpg(pid, 0)
            time.sleep(1.0)
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    return pid


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def cmd_submit(args: argparse.Namespace) -> int:
    cmd: list[str] = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("submit: missing command after --", file=sys.stderr)
        return 2
    if not re.fullmatch(r"[a-z0-9]+", args.agent) or not re.fullmatch(r"[A-Za-z0-9._-]+", args.task):
        print("submit: agent must match [a-z0-9]+ and task [A-Za-z0-9._-]+", file=sys.stderr)
        return 2
    env = dict(item.split("=", 1) for item in args.env)
    spec: dict[str, Any] = {"prereg_id": args.prereg_id, "agent": args.agent, "task": args.task, "cmd": cmd,
                            "cwd": args.cwd, "env": env, "attempt": 1}
    if args.timeout_min is not None:
        spec["timeout_min"] = args.timeout_min
    pending = args.queue_dir / "pending"
    pending.mkdir(parents=True, exist_ok=True)
    name = f"{args.prio}-{utcnow()}-{args.agent}-{args.task}.yaml"
    final = pending / name
    n = 1
    while final.exists():  # same second, same task
        final = pending / f"{args.prio}-{utcnow()}-{args.agent}-{args.task}.{n}.yaml"
        n += 1
    tmp = pending / f".{final.name}.tmp"
    tmp.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    os.rename(tmp, final)  # runner never sees a half-written job
    print(final)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    q: Path = args.queue_dir
    for sub in ("pending", "running", "done", "failed"):
        names = sorted(p.name for p in (q / sub).glob("*.yaml")) if (q / sub).is_dir() else []
        print(f"{sub:8s} {len(names):4d}  " + ("  ".join(names[-5:]) if names else ""))
    lock = q / ".runner.lock"
    if lock.exists():
        with open(lock, "a+", encoding="utf-8") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                print("runner   not running")
            except BlockingIOError:
                fh.seek(0)
                print(f"runner   ACTIVE ({fh.read().strip()})")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    runner = Runner(args.queue_dir, args.repo, args.allow_dirty_debug, gpu_guard=not args.no_gpu_guard)
    if not runner.acquire_lock():
        log("another runner holds queue/.runner.lock; exiting")
        return 3

    def _sig(signum: int, _frame: object) -> None:
        runner.request_stop()
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    log(f"runner pid={os.getpid()} queue={args.queue_dir} allow_dirty_debug(P2)={args.allow_dirty_debug}")
    try:
        return runner.loop(once=args.once)
    except KeyboardInterrupt:
        log("runner stopped")
        return 130


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue-dir", type=Path, default=WORKSPACE_ROOT / "queue")
    ap.add_argument("--repo", type=Path, default=WORKSPACE_ROOT, help="git repo checked for cleanliness")
    sub = ap.add_subparsers(dest="action", required=True)
    s = sub.add_parser("submit", help="enqueue a job")
    s.add_argument("--prio", choices=sorted(PRIO_RANK), required=True)
    s.add_argument("--agent", required=True)
    s.add_argument("--task", required=True)
    s.add_argument("--prereg-id", required=True)
    s.add_argument("--cwd", default=".")
    s.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    s.add_argument("--timeout-min", type=float, default=None)
    s.add_argument("cmd", nargs=argparse.REMAINDER, help="-- argv of the job")
    r = sub.add_parser("run", help="start the single runner")
    r.add_argument("--once", action="store_true", help="drain the queue then exit")
    r.add_argument("--allow-dirty-debug", action="store_true", help="P2 jobs may run on a dirty git tree")
    r.add_argument("--no-gpu-guard", action="store_true", help="do not wait for foreign CUDA processes")
    sub.add_parser("status", help="show queue state")
    args = ap.parse_args(argv)
    args.queue_dir = args.queue_dir.resolve()
    args.repo = args.repo.resolve()
    return {"submit": cmd_submit, "run": cmd_run, "status": cmd_status}[args.action](args)


if __name__ == "__main__":
    sys.exit(main())
