"""GPU numerical check of the compiled MultiScaleDeformableAttention op (run ONLY via the GPU queue).

Mirrors the upstream checks of UEM @ 1d76b9dc ``modeling/modules/pixel_decoder/ops/test.py``
(forward CUDA vs. pure-PyTorch reference in fp64 and fp32, ``gradcheck`` for D in
{30, 32, 64, 71, 1025, 2048, 3096}), with the same seed and shapes, but turns every check into a
hard assert (upstream only prints) and writes a JSON record. Upstream code is imported read-only
from third_party/ (no bytecode written there).

    python scripts/gpu_queue_runner.py submit --prio P2 --agent claude --task msda-verify \
        --prereg-id G0 -- .venv/bin/python -B scripts/verify_msdeformattn.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
WS = Path(__file__).resolve().parents[1]
OPS = WS / "third_party/UEM-likelihood-ratio/modeling/modules/pixel_decoder/ops"
OUT = WS / "results/g0/msdeformattn_verify.json"


def main() -> int:
    import torch
    from torch.autograd import gradcheck

    sys.path.insert(0, str(OPS))
    from functions.ms_deform_attn_func import MSDeformAttnFunction, ms_deform_attn_core_pytorch

    assert torch.cuda.is_available(), "CUDA not available"
    rec: dict = {"device": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
                 "torch": torch.__version__, "checks": []}
    N, M, D = 1, 2, 2
    Lq, L, P = 2, 2, 2
    shapes = torch.as_tensor([(6, 4), (3, 2)], dtype=torch.long).cuda()
    lsi = torch.cat((shapes.new_zeros((1,)), shapes.prod(1).cumsum(0)[:-1]))
    S = sum(int(h * w) for h, w in shapes)
    torch.manual_seed(3)

    def inputs(ch: int):
        v = torch.rand(N, S, M, ch).cuda() * 0.01
        loc = torch.rand(N, Lq, M, L, P, 2).cuda()
        w = torch.rand(N, Lq, M, L, P).cuda() + 1e-5
        w /= w.sum(-1, keepdim=True).sum(-2, keepdim=True)
        return v, loc, w

    with torch.no_grad():
        for name, cast, tol in (("forward_fp64", torch.Tensor.double, {}),
                                ("forward_fp32", torch.Tensor.float, {"rtol": 1e-2, "atol": 1e-3})):
            v, loc, w = inputs(D)
            ref = ms_deform_attn_core_pytorch(cast(v), shapes, cast(loc), cast(w)).cpu()
            out = MSDeformAttnFunction.apply(cast(v), shapes, lsi, cast(loc), cast(w), 2).cpu()
            ok = bool(torch.allclose(out, ref, **tol))
            rec["checks"].append({"name": name, "ok": ok, "max_abs_err": float((out - ref).abs().max()),
                                  "max_rel_err": float(((out - ref).abs() / ref.abs()).max())})
    for ch in (30, 32, 64, 71, 1025, 2048, 3096):
        v, loc, w = inputs(ch)
        args = (v.double().requires_grad_(), shapes, lsi, loc.double().requires_grad_(),
                w.double().requires_grad_(), 2)
        try:
            ok = bool(gradcheck(MSDeformAttnFunction.apply, args))
        except Exception as e:  # gradcheck raises on mismatch
            ok, rec.setdefault("errors", {})[f"grad_D{ch}"] = False, repr(e)[:500]
        rec["checks"].append({"name": f"gradcheck_D{ch}", "ok": ok})
    rec["all_ok"] = all(c["ok"] for c in rec["checks"])
    rec["vram_peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=1))
    return 0 if rec["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
