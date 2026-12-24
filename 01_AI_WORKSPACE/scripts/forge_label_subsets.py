#!/usr/bin/env python3
"""Retro-label PREREG_V2 Forge runs with their evaluation scope (audit #61 corr. 3).

``ForgeRun.finalize`` now writes ``eval_complete`` / ``n_manifest_full`` (+ tags ``subset`` / ``incomplete-eval``) for
every new run. This applies the same rule to the runs uploaded before d812571: the manifest is identified by its
``manifest_sha256`` (config) among the workspace manifests, and a run whose summary ``n_manifest`` differs from that
manifest's item count is a subset. It also links the three superseded provenance-v2 negatives to their v3 runs.

Only summary keys ``eval_complete`` / ``n_manifest_full``, config ``eval_scope`` / ``superseded_by`` and the two tags
are written; metrics are never touched. Default is a dry run; ``--apply`` writes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
ENTITY, PROJECT = "arturseres26-upt", "roadobs-uem"
SUPERSEDED_V3 = {"mrlgf5h2": "q3hrj5dz", "9lvxn5ew": "6k0a38n7", "d62wn6dr": "42p0ucz0"}


def manifest_counts() -> dict[str, tuple[str, int]]:
    out: dict[str, tuple[str, int]] = {}
    for p in [*sorted((WS / "manifests").glob("*.json")), WS / "results/v2/train_cal_v1.manifest.json"]:
        try:
            mj = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(mj, dict) and isinstance(mj.get("items"), list):
            out[hashlib.sha256(p.read_bytes()).hexdigest()] = (str(p.relative_to(WS)), len(mj["items"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    import wandb

    api = wandb.Api(timeout=60)
    counts = manifest_counts()
    plan: list[dict[str, object]] = []
    for run in api.runs(f"{ENTITY}/{PROJECT}", filters={"config.prereg_id": "PREREG_V2"}):
        cfg, summ = run.config, run.summary
        rid = run.id
        if rid in SUPERSEDED_V3:
            plan.append({"run": rid, "action": "superseded_by", "to": SUPERSEDED_V3[rid]})
            if a.apply:
                run.config["superseded_by"] = SUPERSEDED_V3[rid]
                run.tags = list(dict.fromkeys([*run.tags, "superseded"]))
                run.update()
            continue
        n_man = summ.get("n_manifest")
        hit = counts.get(str(cfg.get("manifest_sha256")))
        if n_man is None or hit is None:
            continue
        rel, full = hit
        subset = int(n_man) != full
        want_summ = {"eval_complete": int(not subset), "n_manifest_full": full}
        done = (all(summ.get(k) == v for k, v in want_summ.items())
                and (not subset or (cfg.get("eval_scope") and {"subset", "incomplete-eval"} <= set(run.tags))))
        if done:
            continue
        plan.append({"run": rid, "task": cfg.get("task_id"), "manifest": rel, "n_manifest": int(n_man), **want_summ})
        if a.apply:
            # public-API quirk: Run.update() re-sends the summary fetched with the run, so config/tags go first and
            # the summary keys are written on a freshly fetched run afterwards
            if subset:
                run.config["eval_scope"] = f"subset_{int(n_man)}_of_{full}"
                run.tags = list(dict.fromkeys([*run.tags, "subset", "incomplete-eval"]))
                run.update()
            api.run(f"{ENTITY}/{PROJECT}/{rid}").summary.update(want_summ)
    n_sub = sum(1 for p in plan if p.get("eval_complete") == 0)
    print(json.dumps({"apply": a.apply, "n_planned": len(plan), "n_subset": n_sub, "plan": plan}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
