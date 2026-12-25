#!/usr/bin/env python3
"""V2-S2 H1 · guarded launcher of the 6 expert cache jobs (audit #80 corr. 3 + 6, AMD-V2-S2-H1-01-ADD3 (a)).

The H1 inputs ``q_U`` (UEM fp32) and ``q_F`` (FlowCLAS raw) are cached on TRAIN-FIT-H1 / TRAIN-VAL / N1-VAL by the
existing drivers (``scripts/eval_uem_dd.py --precision fp32``, ``scripts/eval_flowclas.py`` without SAM). RA-60 /
LaF-229 caches were written earlier with ``flowclas.py`` ``4f11bdc0``; the FlowCLAS parity was *measured* only on
DEV-synth (``9bdaa80e`` vs ``675dd40e``), so on RA-60 / LaF the equivalence is a code argument (ADD3 (a)). To keep
the H1 caches on the measured code, this launcher refuses unless the expert runners have exactly the pinned SHA-256:

* ``src/roadobs/inference/flowclas.py`` = ``675dd40e…`` and ``src/roadobs/inference/uem_dd.py`` = ``fb61f755…``.

It also requires: a clean tree; the manifest frozen in ``manifests/`` (``verify_hashes`` OK, governance identity
registered, EXPLORE, split in ``H1_SPLITS``); for a real job the current ``gpu_queue_runner`` job
(``ROADOBS_JOB_ID`` + ``queue/running/<job>.yaml``). ``--dry-run`` = 1 frame, Forge ``disabled``, a separate
``*_dryrun1`` cache tag (the frame-limited cache key never collides with the full slot), then ``du -sb`` of that slot
is printed (disk estimate before the real submits). The launcher runs the driver as a child process (the GPU work
stays in the driver, which hashes its own runner code into the cache key / meta) and re-checks the pins after it.

Usage (inside a queue job)::

    python scripts/v2_h1_cache_job.py run --driver uem --set TRAIN-VAL [--dry-run]
    python scripts/v2_h1_cache_job.py check --driver flowclas --set N1-VAL     # pins + manifest only, no exec
    python scripts/v2_h1_cache_job.py self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[1]
for _p in (WS / "src", WS / "scripts", WS / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

EXPERT_CODE_PINS = {
    "src/roadobs/inference/flowclas.py": "675dd40ea3e9e64331911145034f891d5110ae9bfee64214b050fc0a7d159d96",
    "src/roadobs/inference/uem_dd.py": "fb61f7551226d5549468237a6298f766f63ca5874bb2f8e93de18cbd1ebe9155",
}
RECORDED_CODE = ("scripts/eval_uem_dd.py", "scripts/eval_flowclas.py", "src/roadobs/inference/uem_fast.py",
                 "src/roadobs/cache_io.py")
# frozen names proposed by scripts/v2_h1_static_paste_build.py (MIO_FROZEN_NAME / MIO_SPLIT); Gemini freezes them
H1_SETS = {"TRAIN-FIT-H1": ("manifests/h1_train_fit_v2.manifest.json", "TRAIN-FIT-H1-v2"),
           "TRAIN-VAL": ("manifests/h1_train_val_v2.manifest.json", "TRAIN-VAL-H1-v2"),
           "N1-VAL": ("manifests/h1_n1_val_v2.manifest.json", "N1-VAL-H1-v2")}
H1_SPLITS = frozenset(v[1] for v in H1_SETS.values())
CACHE_TAGS = {"uem": "uem_dd_z1_fp32", "flowclas": "flowclas_raw"}
SETS_SHORT = {"TRAIN-FIT-H1": "fit", "TRAIN-VAL": "val", "N1-VAL": "n1val"}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_expert_pins(root: Path = WS, pins: dict[str, str] = EXPERT_CODE_PINS) -> dict[str, str]:
    got = {rel: sha256_file(root / rel) for rel in pins}
    bad = {rel: got[rel][:12] for rel in pins if got[rel] != pins[rel]}
    if bad:
        raise ValueError(f"audit #80 corr. 3: expert runner code differs from the measured pins {bad}; the H1 cache "
                         "would not be the code whose FlowCLAS parity was measured; REFUSED")
    return got


def git_head_clean() -> tuple[str, bool]:
    head = subprocess.run(["git", "-C", str(WS), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=False).stdout.strip()
    st = subprocess.run(["git", "-C", str(WS), "status", "--porcelain"], capture_output=True, text=True, check=False)
    return head, st.returncode == 0 and not st.stdout.strip()


def check_manifest(set_name: str) -> dict[str, Any]:
    from roadobs import governance
    import verify_hashes

    rel, split = H1_SETS[set_name]
    ok, problems = verify_hashes.verify()
    if not ok:
        raise ValueError(f"verify_hashes failed: {problems[:5]}")
    gid = governance.check_manifest_identity(WS / rel, split)
    if not gid["manifest_registered"] or gid["manifest_tier"] != "EXPLORE" or gid["manifest_split"] not in H1_SPLITS:
        raise ValueError(f"{rel}: not a registered EXPLORE H1 manifest ({gid}); freeze it under DEC-011 first")
    return gid


def check_queue_job(env: dict[str, str], head: str, queue_root: Path = WS / "queue") -> str:
    job = str(env.get("ROADOBS_JOB_ID") or "")
    if (not job or env.get("ROADOBS_GIT_SHA") != head or env.get("ROADOBS_GIT_DIRTY") != "0"
            or not (queue_root / "running" / f"{job}.yaml").is_file()):
        raise ValueError(f"H1 cache job must run as the current gpu_queue_runner job (ROADOBS_JOB_ID={job!r}); "
                         "REFUSED")
    return job


def driver_cmd(driver: str, set_name: str, *, dry_run: bool) -> list[str]:
    rel, _ = H1_SETS[set_name]
    tag = CACHE_TAGS[driver] + ("_dryrun1" if dry_run else "")
    task = f"V2-S2-H1-cache-{driver}-{SETS_SHORT[set_name]}" + ("-dryrun1" if dry_run else "")
    common = ["--manifest", rel, "--track", "obstacle", "--task-id", task, "--prereg-id", "PREREG_V2",
              "--save-cache", "--cache-tag", tag, "--group", "V2-S2-H1-cache",
              "--mode", "disabled" if dry_run else "online", "--stage", "debug" if dry_run else "exp"]
    if driver == "uem":
        return [sys.executable, str(WS / "scripts/eval_uem_dd.py"), *common, "--agent", "claude",
                "--precision", "fp32", "--no-exact-pixel-metrics", *(("--max-frames", "1") if dry_run else ())]
    return [sys.executable, str(WS / "scripts/eval_flowclas.py"), *common, "--agent", "claude",
            *(("--limit", "1") if dry_run else ())]


def preflight(driver: str, set_name: str, *, dry_run: bool) -> dict[str, Any]:
    if driver not in CACHE_TAGS or set_name not in H1_SETS:
        raise ValueError(f"driver {driver!r} / set {set_name!r} not allowed")
    head, clean = git_head_clean()
    if not clean:
        raise ValueError("H1 cache job: git tree not clean; REFUSED")
    pins = check_expert_pins()
    gid = check_manifest(set_name)
    job = check_queue_job(dict(os.environ), head)
    return {"driver": driver, "set": set_name, "dry_run": dry_run, "git_sha": head, "queue_job": job,
            "expert_code_sha256": pins, "recorded_code_sha256": {r: sha256_file(WS / r) for r in RECORDED_CODE},
            "manifest": gid, "cmd": driver_cmd(driver, set_name, dry_run=dry_run)}


def self_test() -> int:
    c: dict[str, bool] = {}
    c["real_pins_match_workspace"] = check_expert_pins() == EXPERT_CODE_PINS
    with tempfile.TemporaryDirectory(dir="/var/tmp") as td:
        r = Path(td)
        for rel in EXPERT_CODE_PINS:
            (r / rel).parent.mkdir(parents=True, exist_ok=True)
            (r / rel).write_bytes((WS / rel).read_bytes())
        c["copied_code_accepted"] = check_expert_pins(r) == EXPERT_CODE_PINS
        f = r / "src/roadobs/inference/flowclas.py"
        f.write_bytes(f.read_bytes() + b"\n# edit\n")
        try:
            check_expert_pins(r)
            c["edited_flowclas_refused"] = False
        except ValueError as e:
            c["edited_flowclas_refused"] = "flowclas.py" in str(e)
        q = r / "queue" / "running"
        q.mkdir(parents=True)
        job = "P1-20261226T000000Z-claude-V2-S2-H1-cache-uem-val"
        (q / f"{job}.yaml").write_text("cmd: [x]\n", encoding="utf-8")
        env = {"ROADOBS_JOB_ID": job, "ROADOBS_GIT_SHA": "a" * 40, "ROADOBS_GIT_DIRTY": "0"}
        c["queue_job_ok"] = check_queue_job(env, "a" * 40, r / "queue") == job
        bad = [dict(env, ROADOBS_GIT_DIRTY="1"), dict(env, ROADOBS_GIT_SHA="b" * 40), {}]
        ok_bad = True
        for e in bad:
            try:
                check_queue_job(e, "a" * 40, r / "queue")
                ok_bad = False
            except ValueError:
                pass
        c["not_a_queue_job_refused"] = ok_bad
    d = driver_cmd("uem", "N1-VAL", dry_run=True)
    c["dryrun_cmd_disabled_1frame_separate_tag"] = ("--max-frames" in d and d[d.index("--mode") + 1] == "disabled"
                                                    and d[d.index("--cache-tag") + 1] == "uem_dd_z1_fp32_dryrun1")
    f_ = driver_cmd("flowclas", "TRAIN-FIT-H1", dry_run=False)
    c["real_cmd_online_full_raw"] = ("--limit" not in f_ and "--use-sam" not in f_
                                     and f_[f_.index("--mode") + 1] == "online"
                                     and f_[f_.index("--cache-tag") + 1] == "flowclas_raw"
                                     and f_[f_.index("--manifest") + 1] == "manifests/h1_train_fit_v2.manifest.json")
    try:
        preflight("uem", "LaF-train-G2-stride5-229", dry_run=True)
        c["non_h1_set_refused"] = False
    except ValueError:
        c["non_h1_set_refused"] = True
    n = sum(c.values())
    for k, v in c.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"v2_h1_cache_job self-test: {n}/{len(c)} PASS")
    return 0 if n == len(c) else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "check"):
        sp = sub.add_parser(name)
        sp.add_argument("--driver", choices=sorted(CACHE_TAGS), required=True)
        sp.add_argument("--set", choices=sorted(H1_SETS), required=True)
        sp.add_argument("--dry-run", action="store_true")
    sub.add_parser("self-test")
    a = ap.parse_args(argv)
    if a.cmd == "self-test":
        return self_test()
    pf = preflight(a.driver, a.set, dry_run=a.dry_run)
    print("[v2_h1_cache_job] preflight: " + json.dumps(pf, sort_keys=True), flush=True)
    if a.cmd == "check":
        return 0
    rc = subprocess.run(pf["cmd"], cwd=str(WS), check=False).returncode
    if rc == 0 and a.dry_run:
        from roadobs.cache_io import CACHE_ROOT, slot_dir

        sd = slot_dir(CACHE_ROOT, H1_SETS[a.set][1], CACHE_TAGS[a.driver] + "_dryrun1")
        du = subprocess.run(["du", "-sb", str(sd)], capture_output=True, text=True, check=False).stdout.strip()
        print(f"[v2_h1_cache_job] dry-run slot {sd}: du -sb = {du}", flush=True)
    if check_expert_pins() != pf["expert_code_sha256"]:
        raise SystemExit("expert runner code changed during the job")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
