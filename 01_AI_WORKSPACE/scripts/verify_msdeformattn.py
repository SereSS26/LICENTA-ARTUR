"""GPU numerical check of the compiled MultiScaleDeformableAttention op (run ONLY via the GPU queue).

Mirrors the upstream checks of UEM @ 1d76b9dc ``modeling/modules/pixel_decoder/ops/test.py``
(forward CUDA vs. pure-PyTorch reference in fp64 and fp32, ``gradcheck`` for D in
{30, 32, 64, 71, 1025, 2048, 3096}), with the same seed, shapes and RNG stream, but turns every
check into a hard assert (upstream only prints) and writes a JSON record. Upstream code is
imported read-only from third_party/ (no bytecode written there).

Deviation from upstream (documented, see coord/HANDOFF/2026-12-14-claude-iter3.md):
  Dense ``gradcheck`` materialises (N*S*M*D) x (N*Lq*M*D) fp64 Jacobians = 1920*D^2 bytes per copy
  (one numerical + two analytical for the reentrancy check). For D=1025/2048/3096 that is
  6.0/24.2/55.2 GB, which cannot fit the 14 GiB vGPU budget (attempt 1 of this job OOM'd there,
  queue/failed/P2-20261214T122540Z-claude-G0-07a-msda-verify.*). For those D we run
  ``gradcheck(fast_mode=True)`` (numerical vs analytical directional derivative v^T J u, own CPU
  generator so the global RNG stream stays upstream-identical) and, for EVERY D, an exact
  analytic check: CUDA backward vs autograd of the pure-PyTorch reference (fp64, same upstream
  grad). Each D also records which col2im backward kernel family it exercises, so coverage of
  the channels>1024 branches (``gm``, ``shm_reduce_v2_multi_blocks``) is explicit.

The process honours the queue's VRAM cap (``ROADOBS_CUDA_MEM_FRACTION`` for P2) via
``roadobs.profiling.apply_vram_budget``.

    python scripts/gpu_queue_runner.py submit --prio P2 --agent claude --task G0-07a-msda-verify \
        --prereg-id G0 --timeout-min 15 -- .venv/bin/python -B scripts/verify_msdeformattn.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
WS = Path(__file__).resolve().parents[1]
OPS = WS / "third_party/UEM-likelihood-ratio/modeling/modules/pixel_decoder/ops"
OUT = WS / "results/g0/msdeformattn_verify.json"
UPSTREAM_CHANNELS = (30, 32, 64, 71, 1025, 2048, 3096)
DENSE_MAX_FRACTION_OF_BUDGET = 0.5  # dense gradcheck only if its Jacobians use <= half the VRAM cap


def col2im_kernel(ch: int) -> str:
    """Backward kernel selected by ms_deformable_col2im_cuda (ms_deform_im2col_cuda.cuh @ 1d76b9dc)."""
    if ch > 1024:
        return "shm_reduce_v2_multi_blocks" if ch % 1024 == 0 else "gm"
    if ch & (ch - 1) == 0:
        return f"shm_blocksize_aware_reduce_v{1 if ch <= 32 else 2}<{ch}>"
    return "shm_reduce_v1" if ch < 64 else "shm_reduce_v2"


def main() -> int:
    import torch
    from torch.autograd import gradcheck

    sys.path.insert(0, str(WS / "src"))
    sys.path.insert(0, str(OPS))
    from functions.ms_deform_attn_func import MSDeformAttnFunction, ms_deform_attn_core_pytorch
    from roadobs.profiling import apply_vram_budget

    assert torch.cuda.is_available(), "CUDA not available"
    fraction = apply_vram_budget("cuda")
    budget_bytes = fraction * torch.cuda.get_device_properties(0).total_memory
    rec: dict = {"device": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
                 "torch": torch.__version__, "job_id": os.environ.get("ROADOBS_JOB_ID"),
                 "git_sha": os.environ.get("ROADOBS_GIT_SHA"), "git_dirty": os.environ.get("ROADOBS_GIT_DIRTY"),
                 "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 "vram_fraction": fraction, "vram_budget_gib": budget_bytes / 2**30, "checks": []}
    N, M, D = 1, 2, 2
    Lq, L, P = 2, 2, 2
    shapes = torch.as_tensor([(6, 4), (3, 2)], dtype=torch.long).cuda()
    lsi = torch.cat((shapes.new_zeros((1,)), shapes.prod(1).cumsum(0)[:-1]))
    S = sum(int(h * w) for h, w in shapes)
    torch.manual_seed(3)
    g_upstream = torch.Generator(device="cuda").manual_seed(12345)  # separate stream: keeps global RNG upstream-identical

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

    for ch in UPSTREAM_CHANNELS:
        v, loc, w = inputs(ch)  # same draw order as upstream test.py
        kernel = col2im_kernel(ch)
        dense_bytes = 3 * (N * S * M * ch) * (N * Lq * M * ch) * 8
        fast = dense_bytes > DENSE_MAX_FRACTION_OF_BUDGET * budget_bytes
        args = (v.double().requires_grad_(), shapes, lsi, loc.double().requires_grad_(),
                w.double().requires_grad_(), 2)
        try:
            ok = bool(gradcheck(MSDeformAttnFunction.apply, args, fast_mode=fast))
        except Exception as e:  # gradcheck raises on mismatch
            ok, rec.setdefault("errors", {})[f"grad_D{ch}"] = False, repr(e)[:500]
        rec["checks"].append({"name": f"gradcheck_D{ch}", "ok": ok, "mode": "fast" if fast else "dense",
                              "dense_jacobian_gb_est": dense_bytes / 1e9, "col2im_kernel": kernel})

        # exact analytic check: CUDA backward vs autograd through the pure-PyTorch reference (fp64)
        try:
            g = torch.rand(N, Lq, M * ch, device="cuda", dtype=torch.float64, generator=g_upstream)
            grads = {}
            for impl in ("cuda", "ref"):
                vv, ll, ww = (t.double().requires_grad_() for t in (v, loc, w))
                out = (MSDeformAttnFunction.apply(vv, shapes, lsi, ll, ww, 2) if impl == "cuda"
                       else ms_deform_attn_core_pytorch(vv, shapes, ll, ww))
                out.backward(g)
                grads[impl] = {"value": vv.grad, "sampling_loc": ll.grad, "attn_weight": ww.grad}
            errs = {k: float((grads["cuda"][k] - grads["ref"][k]).abs().max()) for k in grads["cuda"]}
            finite = all(bool(torch.isfinite(t).all()) for t in grads["cuda"].values())
            ok_bw = finite and all(bool(torch.allclose(grads["cuda"][k], grads["ref"][k])) for k in grads["cuda"])
        except Exception as e:
            ok_bw, errs, rec.setdefault("errors", {})[f"bw_ref_D{ch}"] = False, {}, repr(e)[:500]
        rec["checks"].append({"name": f"backward_vs_ref_D{ch}", "ok": ok_bw, "max_abs_err": errs,
                              "col2im_kernel": kernel})
        del args, v, loc, w
        torch.cuda.empty_cache()

    covered = {c["col2im_kernel"] for c in rec["checks"] if c["name"].startswith("backward_vs_ref") and c["ok"]}
    rec["col2im_kernels_verified"] = sorted(covered)
    rec["all_ok"] = all(c["ok"] for c in rec["checks"])
    rec["vram_peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=1))
    return 0 if rec["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
