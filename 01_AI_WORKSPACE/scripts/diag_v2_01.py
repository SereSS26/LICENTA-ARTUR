#!/usr/bin/env python3
"""DIAG-V2-01 (PREREG_V2 §2): UEM <-> FlowCLAS complementarity + 0-parameter Fisher fusion baseline (E05).

CPU only (reads JSON results and DEC-008 FP16 caches; never touches the GPU, HOLDOUT or SOS).

Subcommands
-----------
``complementarity``  Of the 92 UEM D-D small GT obstacles (50-1024 px) with **zero overlap** (``sIoU == 0.0``) in the
                     D0 parent run (``results/g2/G2-D0-laf-stride5.json``, pinned sha below), how many does FlowCLAS
                     (F-raw / F-official+SAM, each at its own best-pixel-F1 ``thresh_p``) overlap / hit at sIoU >= .25 / .5?
                     GT components come from the frozen evaluator, so ``(image_id, comp_idx)`` identifies the same GT
                     blob in both runs; ``area_px`` equality is asserted per component. Also reports the reverse
                     direction and the oracle-OR recall upper bound (no fusion rule; descriptive only).
``fisher``           E05: ``S(v) = -sum_m log q_m(v)``, ``q_m(v) = (1 + #{u in R : s_m(u) >= s_m(v)}) / (1 + |R|)``
                     with ``R`` = hole-filled road predicted by UEM (``sem_argmax == 0``), fallback = lower image half
                     when ``|R| < 1000``. Experts = UEM ``llr`` + FlowCLAS ``score_raw`` (**E05 primary, fixed here
                     before any fused number exists**; ``--flowclas-key score_sam`` = informative variant, never on
                     LaF-229). Evaluated with the frozen ``eval/smiyc_wrapper.py``; 0 parameters, 0 fitting.

Governance: EXPLORE on RA-60 / OT-val-30 / AT-val-10; on LaF-229 E05 (score_raw) is CONFIRM config #3 of PREREG_V2 §3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))
sys.path.insert(0, str(WS / "eval"))
sys.path.insert(0, str(WS / "scripts"))

D0_PARENT = "results/g2/G2-D0-laf-stride5.json"
D0_PARENT_SHA256 = "9d6cfbf46ffb13a486f2ea2b4bb404b00300934f43a4e994813cf9bfb82d21d4"
SMALL_BINS = ("50_256", "256_1024")
N_D0_ZERO = 92  # 64 (50_256) + 28 (256_1024), results/g2/G2-D0-audit.json per_bin n_zero_overlap
ROAD_TRAIN_ID = 0
MIN_ROAD_PX = 1000
FORBIDDEN = ("holdout", "sos", "noknown", "fishyscapes")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _refuse_forbidden(*texts: str) -> None:
    for t in texts:
        if any(tok in str(t).lower() for tok in FORBIDDEN):
            raise SystemExit(f"refused: {t!r} touches HOLDOUT/SOS")


# ---------------------------------------------------------------------------------------------- core math
def road_reference(sem_argmax: np.ndarray) -> tuple[np.ndarray, bool]:
    """``R`` = hole-filled predicted road; lower-half fallback if ``|R| < MIN_ROAD_PX``. Returns (mask, used_fallback)."""
    from scipy.ndimage import binary_fill_holes

    r = binary_fill_holes(sem_argmax == ROAD_TRAIN_ID)
    if int(r.sum()) >= MIN_ROAD_PX:
        return r, False
    fb = np.zeros_like(r, dtype=bool)
    fb[r.shape[0] // 2:, :] = True
    return fb, True


def q_rank(score: np.ndarray, ref_mask: np.ndarray) -> np.ndarray:
    """``q(v) = (1 + #{u in R : s(u) >= s(v)}) / (1 + |R|)`` for every pixel v (float64, in (0, 1])."""
    s = np.asarray(score, dtype=np.float64)
    ref = np.sort(s[ref_mask].ravel())
    n = ref.size
    n_lt = np.searchsorted(ref, s.ravel(), side="left")  # #{u in R : s(u) < s(v)}
    return ((1.0 + (n - n_lt)) / (1.0 + n)).reshape(s.shape)


def fisher_score(scores: list[np.ndarray], ref_mask: np.ndarray) -> np.ndarray:
    out = np.zeros(scores[0].shape, dtype=np.float64)
    for s in scores:
        out -= np.log(q_rank(s, ref_mask))
    return out.astype(np.float32)


# ---------------------------------------------------------------------------------------------- complementarity
def complementarity(uem: dict[str, Any], other: dict[str, Any], *, expect_zero: int | None = N_D0_ZERO) -> dict[str, Any]:
    o_idx = {(c["image_id"], c["comp_idx"]): c for c in other["per_component"]}
    u_small = [c for c in uem["per_component"] if c["area_bin"] in SMALL_BINS]
    for c in u_small:
        oc = o_idx.get((c["image_id"], c["comp_idx"]))
        if oc is None or oc["area_px"] != c["area_px"]:
            raise ValueError(f"GT component mismatch at {(c['image_id'], c['comp_idx'])}: {c.get('area_px')} vs "
                             f"{None if oc is None else oc['area_px']}")
    zero = [c for c in u_small if c["sIoU"] == 0.0]
    if expect_zero is not None and len(zero) != expect_zero:
        raise ValueError(f"{len(zero)} UEM zero-overlap small comps != expected {expect_zero}")

    def counts(pop: list[dict[str, Any]], idx: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
        res: dict[str, Any] = {}
        for b in (*SMALL_BINS, "all"):
            cb = [c for c in pop if b == "all" or c["area_bin"] == b]
            s = [idx[(c["image_id"], c["comp_idx"])]["sIoU"] for c in cb]
            res[b] = {"n": len(cb), "any_overlap": int(sum(x > 0.0 for x in s)),
                      "siou_ge_025": int(sum(x >= 0.25 for x in s)), "siou_ge_05": int(sum(x >= 0.5 for x in s)),
                      "n_seq": len({c["seq_id"] for c in cb})}
        return res

    u_idx = {(c["image_id"], c["comp_idx"]): c for c in uem["per_component"]}
    o_zero = [o_idx[(c["image_id"], c["comp_idx"])] for c in u_small
              if o_idx[(c["image_id"], c["comp_idx"])]["sIoU"] == 0.0]
    hit = lambda d, c: d[(c["image_id"], c["comp_idx"])]["sIoU"] >= 0.5  # noqa: E731
    n_small = len(u_small)
    return {
        "n_small": n_small,
        "uem_zero_overlap_caught_by_other": counts(zero, o_idx),
        "other_zero_overlap_caught_by_uem": counts(o_zero, u_idx),
        "n_other_zero_overlap": len(o_zero),
        "recall50_small_uem": sum(hit(u_idx, c) for c in u_small) / n_small,
        "recall50_small_other": sum(hit(o_idx, c) for c in u_small) / n_small,
        "recall50_small_oracle_or": sum(hit(u_idx, c) or hit(o_idx, c) for c in u_small) / n_small,
        "both_zero_overlap": sum(1 for c in zero if o_idx[(c["image_id"], c["comp_idx"])]["sIoU"] == 0.0),
    }


# ---------------------------------------------------------------------------------------------- Forge helpers
def _wait_clean_tree(max_wait_min: float, poll_s: float = 30.0) -> None:
    def dirty() -> list[str]:
        r = subprocess.run(["git", "-C", str(WS), "status", "--porcelain"], capture_output=True, text=True, timeout=60)
        return [ln for ln in r.stdout.splitlines() if ln.strip()] if r.returncode == 0 else ["<git status failed>"]
    t0, d = time.time(), dirty()
    while d and time.time() - t0 < max_wait_min * 60.0:
        print(f"[diag_v2_01] tree dirty ({d[:3]}); waiting before Forge upload", flush=True)
        time.sleep(poll_s)
        d = dirty()


def _forge(args: argparse.Namespace, *, split: str, manifest: Path, metrics: dict[str, Any], cfg: dict[str, Any],
           n_eval: int, n_man: int, per_image: list | None, per_component: list | None, out_json: Path,
           tags: tuple[str, ...]) -> None:
    if args.mode == "disabled":
        return
    if args.stage == "exp":
        _wait_clean_tree(args.clean_wait_min)
    from roadobs.tracking import ForgeRun, collect_provenance

    prov = collect_provenance(ckpt_paths={}, manifest_path=manifest)
    allow_nan = {k for k, v in metrics.items() if isinstance(v, float) and np.isnan(v)}
    with ForgeRun(stage=args.stage, task_id=args.task_id, agent="claude", split=split, prereg_id="PREREG_V2",
                  provenance=prov, config=cfg, mode=args.mode, tags=tags) as run:
        run.log_artifact_file(out_json, name=f"{args.task_id}-json", artifact_type="diagnostic")
        run.finalize(n_evaluated=n_eval, n_manifest=n_man, metrics=metrics, per_image=per_image or [],
                     per_component=per_component or [], allow_nan_keys=allow_nan)
        print(f"[diag_v2_01] Logged to Forge: run_id={run.run_id} url={run.url}", flush=True)


# ---------------------------------------------------------------------------------------------- subcommands
def cmd_complementarity(args: argparse.Namespace) -> int:
    d0p = WS / D0_PARENT
    if sha256_file(d0p) != D0_PARENT_SHA256:
        raise SystemExit(f"D0 parent sha mismatch: {d0p}")
    uem = json.loads(d0p.read_text(encoding="utf-8"))
    fpath = WS / args.flowclas_json
    fl = json.loads(fpath.read_text(encoding="utf-8"))
    if (fl["manifest"] != uem["manifest"] or fl["n_evaluated"] != fl["n_manifest"]
            or fl["n_manifest"] != uem["n_manifest"]):
        raise SystemExit("manifest / n_evaluated mismatch between UEM D0 parent and FlowCLAS run")
    res: dict[str, Any] = {"uem_parent": D0_PARENT, "uem_parent_sha256": D0_PARENT_SHA256,
                           "flowclas_json": str(args.flowclas_json), "flowclas_json_sha256": sha256_file(fpath),
                           "flowclas_queue_job": fl.get("queue_job"), "flowclas_git_sha": fl.get("git_sha"),
                           "variants": {}}
    for v in ("raw", "sam"):
        if fl.get(v) is None:
            continue
        r = complementarity(uem, fl[v])
        r["flowclas_thresh_p"] = fl[v]["metrics"]["thresh_p"]
        res["variants"][v] = r
    out = WS / args.out_json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({v: {"caught_of_92": r["uem_zero_overlap_caught_by_other"]["all"],
                          "oracle_or_recall50": round(r["recall50_small_oracle_or"], 4),
                          "uem_recall50": round(r["recall50_small_uem"], 4),
                          "flowclas_recall50": round(r["recall50_small_other"], 4)}
                      for v, r in res["variants"].items()}, indent=2))
    metrics = dict(fl["raw"]["metrics"])  # FlowCLAS F-raw summary satisfies the eval-key contract
    for v, r in res["variants"].items():
        a = r["uem_zero_overlap_caught_by_other"]
        for b in (*SMALL_BINS, "all"):
            for k in ("any_overlap", "siou_ge_025", "siou_ge_05"):
                metrics[f"c92_{v}_{b}_{k}"] = float(a[b][k])
        metrics[f"c92_{v}_oracle_or_recall50"] = r["recall50_small_oracle_or"]
        metrics[f"c92_{v}_both_zero"] = float(r["both_zero_overlap"])
    _forge(args, split=uem["split"], manifest=WS / uem["manifest"], metrics=metrics,
           cfg={"diagnostic": "DIAG-V2-01-complementarity", "uem_parent_sha256": D0_PARENT_SHA256,
                "flowclas_json_sha256": res["flowclas_json_sha256"], "population": "UEM D0 sIoU==0, 50-1024 px"},
           n_eval=fl["n_evaluated"], n_man=fl["n_manifest"], per_image=None, per_component=None, out_json=out,
           tags=("group:V2-02-complementarity", "diag:V2-01", "explore"))
    return 0


def cmd_fisher(args: argparse.Namespace) -> int:
    import smiyc_wrapper as sw
    from eval_uem_dd import load_label
    from roadobs.cache_io import load_cache_meta, read_cached_frame

    man_p = WS / args.manifest
    _refuse_forbidden(str(args.manifest), str(args.uem_cache), str(args.flowclas_cache))
    if "laf" in str(args.manifest).lower() and args.flowclas_key != "score_raw":
        raise SystemExit("LaF-229 CONFIRM budget: only E05 (score_raw) may be evaluated on LaF")
    raw = json.loads(man_p.read_text(encoding="utf-8"))
    entries = sw.load_manifest(man_p)
    u_meta, u_recs = load_cache_meta(WS / args.uem_cache)
    f_meta, f_recs = load_cache_meta(WS / args.flowclas_cache)
    for m in (u_meta, f_meta):
        if Path(m["manifest"]).name != man_p.name:
            raise SystemExit(f"cache manifest {m['manifest']} != {args.manifest}")
    ev = sw.SMIYCEvaluator(entries, sw.EvalConfig(track=args.track, exact_pixel_metrics=not args.no_exact,
                                                  spill_dir="/tmp" if len(entries) > 100 else None))
    n_fb = 0
    for e, item in zip(entries, raw["items"]):
        fu = read_cached_frame(WS / args.uem_cache, u_recs[e.image_id])
        ff = read_cached_frame(WS / args.flowclas_cache, f_recs[e.image_id])
        if fu["llr"].shape != ff[args.flowclas_key].shape:
            raise SystemExit(f"{e.image_id}: shape {fu['llr'].shape} vs {ff[args.flowclas_key].shape}")
        ref, fb = road_reference(fu["sem_argmax"])
        n_fb += int(fb)
        s = fisher_score([fu["llr"].astype(np.float32), ff[args.flowclas_key].astype(np.float32)], ref)
        assert np.isfinite(s).all()
        lbl_p = WS / item["label"]
        if "label_sha256" in item and sha256_file(lbl_p) != item["label_sha256"]:
            raise SystemExit(f"label sha mismatch {e.image_id}")
        ev.add(e.image_id, s, load_label(lbl_p, raw.get("label_remap", {})))
    res = ev.finalize()
    payload = res.forge_payload()
    assert payload["n_evaluated"] == len(entries)
    metrics = dict(payload["metrics"])
    metrics["n_road_fallback"] = float(n_fb)
    out = WS / args.out_json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": raw["split"], "manifest": str(args.manifest), "experts": ["uem.llr", f"flowclas.{args.flowclas_key}"],
                               "uem_cache_key": u_meta["cache_key"], "flowclas_cache_key": f_meta["cache_key"],
                               "n_evaluated": payload["n_evaluated"], "n_manifest": payload["n_manifest"],
                               "metrics": metrics, "per_image": payload["per_image"],
                               "per_component": payload["per_component"]}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: round(v, 4) for k, v in metrics.items() if k in
                      ("AP", "FPR95", "f1_mean", "recall_bin_50_256", "recall_bin_256_1024", "fp_per_frame",
                       "n_road_fallback")}, indent=2))
    exp_id = "E05" if args.flowclas_key == "score_raw" else "E05-sam"
    _forge(args, split=raw["split"], manifest=man_p, metrics=metrics,
           cfg={"experiment_id": exp_id, "fusion": "fisher_q_road", "trainable_params": 0,
                "experts": ["uem.llr", f"flowclas.{args.flowclas_key}"], "road_ref": "fill_holes(UEM sem==road)",
                "uem_cache_key": u_meta["cache_key"], "flowclas_cache_key": f_meta["cache_key"]},
           n_eval=payload["n_evaluated"], n_man=payload["n_manifest"], per_image=payload["per_image"],
           per_component=payload["per_component"], out_json=out,
           tags=("group:V2-02-complementarity", f"exp:{exp_id}", "fusion:fisher"))
    return 0


# ---------------------------------------------------------------------------------------------- self-test
def self_test() -> int:
    rng = np.random.default_rng(0)
    n_ok = 0
    # 1) q_rank == brute force (incl. ties, values outside R)
    s = np.round(rng.normal(size=(17, 23)), 1)
    ref = rng.random((17, 23)) < 0.6
    q = q_rank(s, ref)
    r_vals = s[ref]
    brute = np.array([(1 + np.sum(r_vals >= v)) / (1 + r_vals.size) for v in s.ravel()]).reshape(s.shape)
    assert np.allclose(q, brute), "q_rank != brute force"; n_ok += 1
    assert (q > 0).all() and (q <= 1).all(); n_ok += 1
    # 2) Fisher: invariant to strictly monotone per-expert transforms (rank-based)
    a, b = rng.normal(size=(20, 30)), rng.normal(size=(20, 30))
    ref = np.ones((20, 30), bool)
    assert np.allclose(fisher_score([a, b], ref), fisher_score([np.exp(a), 3 * b + 7], ref), atol=1e-5); n_ok += 1
    # 3) the top-scoring pixel in both experts gets the max fused score
    a[3, 4] = b[3, 4] = 100.0
    f = fisher_score([a, b], ref)
    assert np.unravel_index(np.argmax(f), f.shape) == (3, 4); n_ok += 1
    # 4) road reference: holes filled; lower-half fallback
    sem = np.full((40, 50), 5, np.uint8); sem[10:35, 5:45] = 0; sem[20:24, 20:24] = 13  # obstacle hole in road
    r, fb = road_reference(sem)
    assert not fb and r[21, 21] and r.sum() == 25 * 40; n_ok += 1
    r2, fb2 = road_reference(np.full((40, 50), 5, np.uint8))
    assert fb2 and r2[20:].all() and not r2[:20].any(); n_ok += 1
    # 5) complementarity counting on a toy pair
    def comp(img, i, area, b, siou, seq="s0"):
        return {"image_id": img, "comp_idx": i, "area_px": area, "area_bin": b, "sIoU": siou, "seq_id": seq}
    uem = {"per_component": [comp("a", 0, 100, "50_256", 0.0), comp("a", 1, 500, "256_1024", 0.0, "s1"),
                             comp("b", 0, 80, "50_256", 0.7), comp("b", 1, 5000, "4096_inf", 0.0)]}
    oth = {"per_component": [comp("a", 0, 100, "50_256", 0.6), comp("a", 1, 500, "256_1024", 0.1, "s1"),
                             comp("b", 0, 80, "50_256", 0.0), comp("b", 1, 5000, "4096_inf", 0.9)]}
    c = complementarity(uem, oth, expect_zero=2)
    al = c["uem_zero_overlap_caught_by_other"]["all"]
    assert (al["n"], al["any_overlap"], al["siou_ge_025"], al["siou_ge_05"], al["n_seq"]) == (2, 2, 1, 1, 2); n_ok += 1
    assert c["other_zero_overlap_caught_by_uem"]["all"]["siou_ge_05"] == 1 and c["both_zero_overlap"] == 0; n_ok += 1
    assert abs(c["recall50_small_oracle_or"] - 2 / 3) < 1e-12 and abs(c["recall50_small_uem"] - 1 / 3) < 1e-12; n_ok += 1
    # 6) refusals: expected-count mismatch, GT mismatch, forbidden splits
    for bad in (lambda: complementarity(uem, oth, expect_zero=92),
                lambda: complementarity(uem, {"per_component": [dict(x, area_px=x["area_px"] + 1) for x in oth["per_component"]]}, expect_zero=2),
                lambda: _refuse_forbidden("manifests/holdout.json"), lambda: _refuse_forbidden("cache/score_maps/SOS")):
        try:
            bad()
        except (ValueError, SystemExit):
            n_ok += 1
        else:
            raise AssertionError("refusal not raised")
    # 7) pinned D0 parent reproduces exactly 92 zero-overlap small comps (64 + 28)
    d0 = json.loads((WS / D0_PARENT).read_text(encoding="utf-8"))
    assert sha256_file(WS / D0_PARENT) == D0_PARENT_SHA256
    z = [x for x in d0["per_component"] if x["area_bin"] in SMALL_BINS and x["sIoU"] == 0.0]
    assert len(z) == 92 and sum(x["area_bin"] == "50_256" for x in z) == 64; n_ok += 1
    assert complementarity(d0, d0)["uem_zero_overlap_caught_by_other"]["all"]["any_overlap"] == 0; n_ok += 1
    print(json.dumps({"diag_v2_01_self_test": "PASS", "checks": n_ok}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("complementarity", "fisher"):
        p = sub.add_parser(name)
        p.add_argument("--task-id", required=True)
        p.add_argument("--out-json", type=Path, required=True)
        p.add_argument("--stage", default="exp", choices=("smoke", "debug", "exp"))
        p.add_argument("--mode", default="online", choices=("online", "offline", "disabled"))
        p.add_argument("--clean-wait-min", type=float, default=5.0)
        if name == "complementarity":
            p.add_argument("--flowclas-json", type=Path, default=Path("results/v2/flowclas_laf229.json"))
        else:
            p.add_argument("--manifest", type=Path, required=True)
            p.add_argument("--track", choices=("obstacle", "anomaly"), required=True)
            p.add_argument("--uem-cache", type=Path, required=True)
            p.add_argument("--flowclas-cache", type=Path, required=True)
            p.add_argument("--flowclas-key", default="score_raw", choices=("score_raw", "score_sam"))
            p.add_argument("--no-exact", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    if args.self_test:
        return self_test()
    if args.cmd == "complementarity":
        return cmd_complementarity(args)
    if args.cmd == "fisher":
        return cmd_fisher(args)
    ap.error("choose --self-test or a subcommand")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
