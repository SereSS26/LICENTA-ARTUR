#!/usr/bin/env python3
"""DEC-008 fast-mode parity verdict (CPU, read-only): reference eval JSON vs candidate eval JSON of the SAME frames.

Bars (DEC-008 / iter-#57 plan): |dAP| <= 0.1 pp and |df1_mean| <= 0.5 pp; reported alongside dFPR95, dsIoU_gt, dPPV,
dfp_per_frame, latency speed-up (p50 ratio) and VRAM delta. Refuses pairs whose manifests, frame lists or n_evaluated
differ. Usage::

    python scripts/v2_parity_report.py REF.json CAND.json [REF2.json CAND2.json ...] [--out results/v2/parity.json]
    python scripts/v2_parity_report.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[1]
BAR_AP_PP, BAR_F1_PP = 0.1, 0.5
KEYS = ("AP", "FPR95", "f1_mean", "sIoU_gt", "PPV", "fp_per_frame")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare(ref: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    for k in ("manifest", "n_evaluated", "n_manifest"):
        if ref.get(k) != cand.get(k):
            raise SystemExit(f"parity pair mismatch on {k}: {ref.get(k)} vs {cand.get(k)}")
    ids_r = [r["image_id"] for r in ref["per_image"]]
    ids_c = [r["image_id"] for r in cand["per_image"]]
    if ids_r != ids_c:
        raise SystemExit("parity pair evaluates different frame lists")
    mr, mc = ref["metrics"], cand["metrics"]
    d = {f"d_{k}_pp" if k != "fp_per_frame" else "d_fp_per_frame": (mc[k] - mr[k]) * (100.0 if k != "fp_per_frame" else 1.0)
         for k in KEYS}
    out = {
        "n_evaluated": ref["n_evaluated"],
        "ref": {k: mr[k] for k in KEYS + ("lat_p50_ms", "vram_peak_alloc_gib")},
        "cand": {k: mc[k] for k in KEYS + ("lat_p50_ms", "vram_peak_alloc_gib")},
        **d,
        "speedup_p50": mr["lat_p50_ms"] / mc["lat_p50_ms"],
        "d_vram_peak_alloc_gib": mc["vram_peak_alloc_gib"] - mr["vram_peak_alloc_gib"],
        "pass_AP": abs(d["d_AP_pp"]) <= BAR_AP_PP,
        "pass_f1": abs(d["d_f1_mean_pp"]) <= BAR_F1_PP,
    }
    out["verdict"] = "PASS" if out["pass_AP"] and out["pass_f1"] else "FAIL"
    return out


def _desc(p: Path, j: dict[str, Any]) -> dict[str, Any]:
    return {"json": str(p.relative_to(WS)) if p.is_relative_to(WS) else str(p), "sha256": _sha(p),
            "precision": j.get("precision", "fp32"), "window_batch": j.get("window_batch", 0),
            "attn": j.get("attn", "naive"), "worker_git_sha": j.get("git_sha"), "queue_job": j.get("queue_job"),
            "split": j.get("split"), "max_frames": j.get("max_frames")}


def _self_test() -> int:
    base = {"manifest": "m.json", "n_evaluated": 2, "n_manifest": 2, "per_image": [{"image_id": "a"}, {"image_id": "b"}],
            "metrics": {"AP": 0.9, "FPR95": 0.1, "f1_mean": 0.5, "sIoU_gt": 0.4, "PPV": 0.5, "fp_per_frame": 1.0,
                        "lat_p50_ms": 1000.0, "vram_peak_alloc_gib": 1.0}}
    ok = {}
    c = json.loads(json.dumps(base))
    c["metrics"].update(AP=0.9009, f1_mean=0.504, lat_p50_ms=250.0)
    r = compare(base, c)
    ok["pass_within_bars"] = r["verdict"] == "PASS" and abs(r["speedup_p50"] - 4.0) < 1e-12
    c["metrics"]["f1_mean"] = 0.4823
    ok["fail_f1_bar"] = compare(base, c)["verdict"] == "FAIL"
    c = json.loads(json.dumps(base))
    c["metrics"]["AP"] = 0.8985
    ok["fail_ap_bar"] = compare(base, c)["verdict"] == "FAIL"
    c = json.loads(json.dumps(base))
    c["per_image"] = [{"image_id": "b"}, {"image_id": "a"}]
    try:
        compare(base, c)
        ok["refuses_frame_mismatch"] = False
    except SystemExit:
        ok["refuses_frame_mismatch"] = True
    good = all(ok.values())
    print(json.dumps({"v2_parity_report_self_test": "PASS" if good else "FAIL", **ok}))
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return _self_test()
    if not a.pairs or len(a.pairs) % 2:
        raise SystemExit("give REF CAND pairs")
    rows = []
    for rp, cp in zip(a.pairs[0::2], a.pairs[1::2]):
        rp, cp = (p if p.is_absolute() else WS / p for p in (rp, cp))
        rj, cj = (json.loads(p.read_text(encoding="utf-8")) for p in (rp, cp))
        row = {"ref_run": _desc(rp, rj), "cand_run": _desc(cp, cj), **compare(rj, cj)}
        rows.append(row)
        print(f"{row['ref_run']['split']:<28} {cp.stem:<44} dAP {row['d_AP_pp']:+.3f} pp  df1 {row['d_f1_mean_pp']:+.3f} pp"
              f"  dFPR95 {row['d_FPR95_pp']:+.3f} pp  speedup {row['speedup_p50']:.2f}x  -> {row['verdict']}")
    rep = {"bars": {"abs_dAP_pp": BAR_AP_PP, "abs_df1_mean_pp": BAR_F1_PP}, "pairs": rows,
           "all_pass": all(r["verdict"] == "PASS" for r in rows)}
    if a.out is not None:
        out = a.out if a.out.is_absolute() else WS / a.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
