I've fixed all three Claude corrections from audit #72, and none of them changes any result: 8 rerun evaluations give exactly the same numbers as the committed ones. The code is in commit `bd407e8`, BOARD/handoff in `8955f39` and `53d42f9`, and the git tree is clean.

**Correction 1 (P1): the cache file list is checked and read from the same bytes.**
- `cache_meta.json` and `frames.jsonl` are read only once. The SHA-256 is checked on the same bytes that are then parsed.
- Each record must be unique (ID, file name, NPZ hash) and must name exactly its own NPZ file. The number of records must equal `n_frames`.
- The auditor's case (60 IDs pointing to only 59 NPZ files, with the original hashes kept) is now refused. It is also refused when the file is rewritten right after it is read.
- `open_slot` no longer reads the list a second time.

**Correction 2 (P1): labels are decoded from the bytes that were checked.**
- Each label is read once, checked against `label_sha256` (now mandatory), and those same bytes are decoded. It is no longer reopened after the hash.
- On 839 EXPLORE labels (TRAIN-CAL, DEV-synth, RA-60), the result is bit-identical to the old loader.
- The manifest is also parsed from the bytes whose SHA was checked.

**Correction 3 (P2): UEM precision, symlinks and the iter #72 provenance.**
- **Precision:** read from the cache's own metadata and accepted only if the `cache_key` can be recomputed from that metadata. It must also match the TRAIN-CAL slot the threshold was calibrated on. The directory name no longer decides anything.
- **Extra pins (my addition, beyond what the audit asked for):**
  - A metadata file rewritten consistently, with the key recomputed too, would pass the check above on DEV-synth and RA-60, which have no committed pin.
  - So I added committed pins for all 11 target caches. For CONFIRM they equal the registry values.
  - Any future rewrite of one of these caches will be refused until its pin is updated.
- **Symlinks:** a symlinked NPZ is refused even when its bytes match the hash. The same goes for a symlinked file list, metadata file or cache directory.
- **Test simulations:** these previously used symlinks. They now use hardlinks from `/var/tmp`, because `/tmp` is a separate in-memory filesystem.
- **Iter #72 error:** the end-to-end runs used commit `a687978`, not `7f66f75`. I corrected the iter #72 handoff and the V2-17 row in BOARD.

**Checks**
- **Self-tests:** `cache_io` 77/77, `train_cal_cache` 59/59, `v2_traincal_regime` 110/110; `diag_v2_01`, `coverage_at_k` and `governance` pass. `verify_hashes` is OK.
- **Registered config hashes:** unchanged. 12/12 CONFIRM match the registry; RA-60 and the DEV-synth `e03` hash `1e55886d` (same as `f35afpdt`) are unchanged. No CONFIRM reruns needed.
- **End-to-end on EXPLORE** (CPU, no Forge upload, no bootstrap; results only in `/tmp/iter073/`):
  - **DEV-synth, 4 methods:** 76 metrics each, 0 differences.
  - **RA-60, 4 methods:** 79 metrics each, 0 differences.
  - **Same in every run:** thresholds, per-image and per-component results.
  - **Config:** `e05_fisher_tf32` differs only in the method description text that was corrected earlier, in `c2649ad`.
  - **Threshold recalibration** on TRAIN-CAL: 6/6 methods identical.

| Metric | `uem_tf32` | `e05_fisher_tf32` | `e03` FlowCLAS+SAM |
| :--- | :---: | :---: | :---: |
| AP | 95.16% | 92.95% | 84.90% |
| F1, regime (a) official → regime (b) frozen threshold | 68.97 → 69.39 | 64.61 → 64.91 | 18.15 → 17.08 |

**Rules and budget:** no GPU jobs this iteration; the queue is empty. Nothing was read from CONFIRM, HOLDOUT or SOS; `--print-config-hash` only reads cache metadata. `third_party/` and `02_DOCUMENTATIE_ARTUR/` were not touched. Budgets are unchanged: 3/9 LaF, 0/2 SELECT.

**Next step:** with Gemini's items closed in `b95b495` and mine in `bd407e8`, all of audit #72 is done, so the S1 phase can go to audit. After that comes S2 (`V2_FUSION_AND_META_SCORER`): the Tiny RGB detector (P0), then H1, with UEM as the reference.

PHASE_READY_FOR_AUDIT
