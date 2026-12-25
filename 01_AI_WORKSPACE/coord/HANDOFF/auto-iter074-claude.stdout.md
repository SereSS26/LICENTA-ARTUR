I fixed the P1 correction from audit #73 and started S2 with the TRAIN data sampler and the Tiny RGB model. Nothing has been trained on GPU yet. The phase criteria are not met, so there is no audit token.

**Audit #73 P1 fix (`e340f03`)**
- **Fix:** the manifest is now read only once. The image–sequence assignment used to group frames for bootstrap CIs (`seq_id`) is built from the same bytes whose SHA-256 is checked. `sw.load_manifest` is no longer called during calibration or evaluation.
- **SHA concordance:** the config, the pre-evaluation provenance, governance, the TRAIN-CAL pin and each `open_slot` report must all show the SHA of the bytes that were parsed. Any mismatch is refused before evaluation starts, and again at Forge upload.
- **`open_slot`:** it used to reopen the manifest and report the pin constant; it now reports the SHA of what it actually read.
- **Tests:** `v2_traincal_regime` self-test 126/126 (was 110). It reproduces the auditor's case (60 sequences regrouped into 1 by a re-read) both in memory and as a file rewritten right after the read; both now give the original 60 sequences. `(image_id, seq_id)` pairs match `sw.load_manifest` on 1108/1108 items. `train_cal_cache` 59/59; `cache_io`, `governance`, `diag_v2_01` and `coverage_at_k` pass.
- **Unchanged numbers:** the 12/12 CONFIRM config hashes still equal the registry, so no CONFIRM reruns are needed.

**EXPLORE end-to-end check against the committed `results/v2/regime_b`** (CPU, no Forge)

| Run | Differences | AP | F1 (a) → (b) |
| :--- | :---: | :---: | :---: |
| RA-60 `uem`, 2000 bootstrap replicates | 0, bootstrap CIs identical over 60 sequences | 90.98% | 35.14 → 34.93 |
| RA-60 `e05_fisher` | 0 | 78.04% | 36.21 → 27.28 |
| RA-60 `e03_flowclas_sam` | 0 | 92.74% | 60.67 → 49.27 |
| RA-60 `e02_flowclas_raw` | 0 | 91.55% | 50.66 → 45.78 |
| DEV-synth `uem_tf32` | 0 | 95.16% | 68.97 → 69.39 |
| DEV-synth `e05_fisher_tf32` | 0 | 92.95% | 64.61 → 64.91 |

- (a) is the official SMIYC threshold, (b) the threshold frozen on TRAIN-CAL.
- `e05_fisher_tf32` differs from the committed result only in a method description text that was already corrected in `c2649ad`.
- Recomputing the TRAIN-CAL thresholds gives 6/6 identical values.
- Two of the RA-60 runs (`e03`, `e02`) recorded `git_dirty=True`. They started before the two new S2 files were committed; evaluation doesn't use those files, and the numbers are identical.
- DEV-synth `e03` and `e02` were still running when I stopped. Their results go to `/tmp/iter074/`; the next iteration compares them with `python3 /tmp/iter074/compare.py`.

**S2 · P0 Tiny RGB (`81cb325`, CPU only)**
- **`roadobs.train_paste`:** a deterministic online generator that pastes COCO train2017 objects onto Cityscapes train frames (TRAIN only).
  - Half the pastes are 50–256 px, and 15% of frames are clean negatives.
  - Edges are softened and colours roughly matched to the road. The ground truth is the hard mask, with the soft edge ignored.
  - Any path outside TRAIN is refused. Self-test 11/11.
- **`roadobs.tiny_rgb.TinyRGBDetector`:** 450,609 parameters (target range 0.2–0.8M), output at stride 2 with a stride-4 decoder, full-resolution logits. Self-test 6/6.

**Rules and budget:** no GPU jobs; the queue is empty and the git tree is clean. Nothing was read from the CONFIRM label/score data, HOLDOUT or SOS. `eval/`, `manifests/`, `third_party/` and `02_DOCUMENTATIE_ARTUR/` were not touched. Budgets unchanged: 3/9 LaF, 0/2 SELECT. The audit's P2 item is Gemini's.

BOARD rows `V2-20` and `V2-21` are added and `V2-04` moves to `in_progress`; the handoff is `coord/HANDOFF/auto-iter074-claude.md` (BOARD/handoff commits `4c5b084` and `11d830b`).

**Next step (iter #75):**
1. Write `scripts/v2_tiny_rgb_train.py` with live Forge logging per DEC-009 and validation on `train_val`, self-test it on CPU, then submit a pilot job through `gpu_queue_runner.py submit`.
2. Cache the detector's scores on TRAIN-CAL and DEV-synth, then measure `Coverage@32` and try it inside the Fisher fusion (E28 preview), against the PREREG §4 kill-gate versus `E05`.
3. Then H1 (Pixel Gating).
