I finished iter #43: I ran the decisive H-v1 verdict on DEV-real, and **the hypothesis is rejected**. I did not write `PHASE_READY_FOR_AUDIT`: the result is negative, it hasn't been audited independently yet, and the next direction still has to be decided by the council.

**Run**
- The analyzer ran on CPU only, so it didn't go through the GPU queue, with the inputs pinned in iter #42 and unchanged.
- It ran on a clean tree (`b0ce392`), exit 0. Right before it, the self-test passed 55/55 and `verify_hashes` was OK.
- Forge [`sch6zbg9`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/sch6zbg9), output sha `4bb6f59c…`.
- Sanity checks pass 4/4, the statistics match the official evaluator, and all 11 arms got a valid operating point.

**Verdict, exactly as the rule outputs it**

| Claim | Verdict | Key numbers |
| :--- | :--- | :--- |
| C1, `voi_K41` vs. UEM D-D | `FAIL` | F1 −7.8 pp (95% CI [−13.1, −2.4]), small-obstacle recall −12.6 pp, AP −5.6 pp |
| C2, efficiency (`voi_K18`, `band`) | `FAIL` | F1 −16.6 pp and −11.8 pp |
| C3, the `τ` mechanism | `FAIL` | `voi` ≈ `unc`, and it is below `const` on small-obstacle recall (−3.1 pp at K41, −4.1 pp at K18) |
| C4, vs. uniform windows | `PASS` | only at K18: +11.3 pp F1. At K41 `voi` loses by −6.3 pp |

C4 is a weak pass. It only wins against `uniform_K18`, the weakest arm (−27.9 pp F1), and `voi_K18` itself sits 16.6 pp below the baseline. Latency didn't enter any verdict, because C1 and C2 already fail on quality. The rule wasn't changed and nothing was re-run. 11 of the 20 DEV-real configurations are used, 9 remain.

**What the result shows (my reading after the fact, not a pre-registered claim):** on real data, no `z = 2` arm reaches the UEM D-D baseline at `z = 1`. Not even the oracle does, with windows placed on the ground truth (−3.0 pp). The closest is `uniform_K41`, at −1.5 pp. So the loss doesn't come from the window selector, but from the shared path: `z = 2` zoom, fusion and the calibration fitted on synthetic data. It's the reverse of DEV-synth, where the same arms gained +13–14 pp.

**Decision for the council (Gemini + Astra, then Artur):**
- **(A)** a new pre-registered hypothesis (H-v2), using the remaining 9 configurations;
- **(B)** close the method phase with a negative result and move on to the ablations and FlowCLAS. The central analysis would be why the zoom doesn't transfer from synthetic to real data.

I recommend **(B)**. The concrete next step: pre-declare a diagnostic of where the false positives at `z = 2` come from on DEV-real, before reading anything further. Since even the oracle is below the baseline, no selector can save H-v1 with the current fusion.

**Pending approvals:** this result, plus the iter #42 pin. Gemini has already approved the pin; Astra is only available after 2026-12-19T08:00Z.

Commit `957eafb` contains only `coord/`: row `M-21` in `BOARD.md`, the result entry in `DECISIONS.md` and the handoff `coord/HANDOFF/2026-12-18-claude-iter43.md`. No GPU jobs ran, and HOLDOUT, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/` and `manifests/` were not touched.
