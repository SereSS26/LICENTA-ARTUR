#!/usr/bin/env python3
"""Retro-edit config + tags of three Forge runs (audit #64 corr. 1 and 3). The summary is never touched.

* ``usa48px5`` (ABAB r2, upload-only, no GFLOPs, no live DEC-009 session) -> ``superseded_by=ht5pz468`` (ABAB r3, live
  session, GFLOPs A=B, verify_json passed). r2 stays in the record as a replication of the speedup.
* ``d35tvnws`` / ``nzl4isfl`` (FlowCLAS RA-60 live, queue job ``P1-20261224T175340Z-claude-...``) were labelled
  ``agent=gemini`` by the old ``--agent`` default -> ``agent=claude`` (+ ``agent_erratum``), tag
  ``agent:gemini`` -> ``agent:claude``. The display names keep their old prefix, so lookups by name still work.

Idempotent (runs that already hold the target values are skipped). Dry run by default; ``--apply`` writes, then
``--verify`` (run it in a NEW process, see the wandb retro-edit quirk) checks the state with ``api.runs``.
"""

from __future__ import annotations

import argparse
from typing import Any

ENTITY, PROJECT = "arturseres26-upt", "roadobs-uem"
R3_REASON = ("DEC-009: r2 was uploaded from a saved JSON without a live ForgeRun session (no System telemetry) and "
             "without GFLOPs; r3 ht5pz468 = live session + GFLOPs A=B + verify_json; r2 kept as a replication "
             "(per-frame A/B median 2.114 vs 2.113)")
AGENT_ERR = ("queue job P1-20261224T175340Z-claude-V2-02-h-flowclas-ra60-e03-live-dec009 (Claude); the old "
             "eval_flowclas --agent default 'gemini' was fixed in 598d85b; retro-corrected in iter #65")
PLAN: dict[str, dict[str, Any]] = {
    "usa48px5": {"config": {"superseded_by": "ht5pz468", "superseded_reason": R3_REASON},
                 "add": ["superseded"], "drop": []},
    "d35tvnws": {"config": {"agent": "claude", "agent_erratum": AGENT_ERR}, "add": ["agent:claude"],
                 "drop": ["agent:gemini"]},
    "nzl4isfl": {"config": {"agent": "claude", "agent_erratum": AGENT_ERR}, "add": ["agent:claude"],
                 "drop": ["agent:gemini"]},
}


def _ok(run: Any, want: dict[str, Any]) -> bool:
    tags = set(run.tags)
    return (all(run.config.get(k) == v for k, v in want["config"].items())
            and set(want["add"]) <= tags and not (set(want["drop"]) & tags))


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true")
    g.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    import wandb

    api = wandb.Api(timeout=60)
    runs = {r.id: r for r in api.runs(f"{ENTITY}/{PROJECT}", filters={"name": {"$in": sorted(PLAN)}},
                                      per_page=500) if r.id in PLAN}
    missing = sorted(set(PLAN) - set(runs))
    if missing:
        raise SystemExit(f"runs not found: {missing}")
    bad = 0
    for rid, want in PLAN.items():
        run = runs[rid]
        done = _ok(run, want)
        if a.verify:
            print(f"{rid}: {'OK' if done else 'NOT APPLIED'} agent={run.config.get('agent')} "
                  f"superseded_by={run.config.get('superseded_by')} tags={sorted(run.tags)}")
            bad += not done
            continue
        if done:
            print(f"{rid}: already applied, skip")
            continue
        print(f"{rid}: {'apply' if a.apply else 'would apply'} config={sorted(want['config'])} "
              f"+tags={want['add']} -tags={want['drop']}")
        if a.apply:
            for k, v in want["config"].items():
                run.config[k] = v
            run.tags = [t for t in dict.fromkeys([*run.tags, *want["add"]]) if t not in want["drop"]]
            run.update()
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
