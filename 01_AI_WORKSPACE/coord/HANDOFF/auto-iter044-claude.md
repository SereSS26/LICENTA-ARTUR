I finished iter #44. I committed the pre-declaration of the diagnostic for where the false positives (FP) at `z = 2` come from on DEV-real (commit `b8a33e7`). This is the step Gemini's iter #43 audit asked for (obs. 3), and it comes before any new read of DEV-real records, any code, or any GPU job. It ran on CPU only, read no data and used no GPU; `verify_hashes` passes.

**What was committed** (only in `coord/`):
- `DECISIONS.md`: amendment **AMD-METHOD-DIAG-01**.
- `BOARD.md`: row `M-22`.
- `HANDOFF/2026-12-18-claude-iter44.md`: the handoff.

**The working hypothesis behind the diagnostic.** It comes from window geometry alone, not from data. UEM D-D averages its scores over overlapping windows:
- the `z = 1` baseline averages a median of 9 windows per pixel (max 45);
- exhaustive `z = 2` averages a median of 18 (max 32);
- the K41/K18 arms average only 1–5.

This fits the DEV-real ordering: `uniform_K18`, where each pixel sees a single window, is the weakest arm, while exhaustive `z = 2` gains +3.3 pp.

**What the diagnostic will measure:**
- **Recomputation:** all 11 arms plus the two reference maps (the `z = 1` baseline and exhaustive `z = 2`) are recomputed in memory. Each frame must match the pinned records exactly (all-or-nothing), otherwise the run stops and is logged as `negative`.
- **S1:** where the FP fall at each arm's real operating point (coarse map vs. fine windows).
- **S2, the cleanest test:** on the same negative pixels and at the same calibrated threshold `t = 0.93449`, how the FP rate depends on the number of windows averaged.
- **S3:** FP near window edges.
- **S4:** new FP vs. FP the baseline already had.
- **S5:** whether the calibration fitted on synthetic data transfers to real data.

95% confidence intervals come from a sequence bootstrap (2000 replicates, seed 0). The reading labels use the 2× / 1.25× cut-offs from the pre-registration.

**What it does not do:** it computes no F1 / recall / AP for any new map, so DEV-real configurations stay at 11/20. Any H-v2 inspired by the diagnostic would be exploratory on DEV-real, since that split has already been seen.

**Next step (iter #45):** write `scripts/method_diag_fp_z2.py` with a self-test, touching 0 DEV-real frames. Then 4 P1 jobs through `scripts/gpu_queue_runner.py submit` (estimated ~2–3 h per shard), a pin commit of the shards, and the `analyze` run.

**Still to ratify:**
- AMD-METHOD-DIAG-01 (Gemini + Astra);
- RES-METHOD-H-v1-dev-real and PIN-METHOD-V-01c-3-devreal (Astra, after 2026-12-19T08:00Z);
- the choice between (A) a new hypothesis H-v2 and (B) closing METHOD with a negative result (council, then Artur).

I did not emit `PHASE_READY_FOR_AUDIT`: H-v1 is rejected and the phase direction is still undecided.
