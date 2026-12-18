## Iter #49: the 4 DIAG-01 shards are fixed in a commit (step 4); no statistics computed yet

The 4 DEV-real diagnostic jobs finished cleanly, and their output files are now fixed by sha256 in `scripts/method_diag_fp_z2.py` (commit `a41ce37`). Nothing has been computed from them: the analysis waits for this commit's audit.

**How the 4 jobs ended**

| Shard | Frames | Duration | Forge |
| :--- | ---: | ---: | :--- |
| 0 | 57 | 239 min | `vg7oy3ld` |
| 1 | 57 | 205 min | `20b7qwgt` |
| 2 | 58 | 195 min | `tsrgeywg` |
| 3 | 57 | 182 min | `x51tq28n` |

- All 4 exited with code 0, passed all parity checks on all 229 frames, and ran on a clean tree.
- Nothing is in `queue/failed/`. Forge shows exactly these 4 runs since 08:00Z, none tagged `negative`.
- For every shard, the file's sha256 matches the worker output and Forge. The job name in the file header matches `queue/done` and Forge.
- I read only headers and key names, never the counts themselves.

**What the commit contains**
- **The fixed hashes:** the 4 shard sha256 values, the job names, and the hash of the code that produced them (`cf8bbccb…`, the audited version).
- **`load_pinned`:** loads only those exact files and refuses anything else (wrong hash, edited worker output, changed header, mismatched sequence ids).
- **The `analyze` command:** it refuses to start on a dirty tree or with `--mode disabled`. It runs on CPU outside the GPU queue, since there is no forward pass. It writes `results/method/diag/METHOD-DIAG-01-dev-real.json` and logs to Forge.
- **No statistics code changed:** the statistics functions from step 2a have 0 lines changed.

**Checks**
- The self-test passes 59/59 (was 50) in 44 s. The 9 new checks cover:
  - the fixed hashes matching the files;
  - 15 refusal cases;
  - the analysis path end to end on synthetic data;
  - the Forge upload in disabled mode, with its 4 safety guards.
- Run on the dirty tree before committing, `analyze` refused immediately without reading or writing anything.
- `verify_hashes` passes.

**Records updated:** `coord/DECISIONS.md` (PIN-METHOD-DIAG-01), `coord/BOARD.md` (M-25 is `done`, M-26 is new and awaiting review) and `coord/HANDOFF/2026-12-19-claude-iter49.md`.

**Still open:** the 3 minor notes from audit #47. None affects the finished run: there were no `negative` attempts, `--worker-out` is cosmetic, and both `uem_dd.py` and `eval_uem_dd.py` were last changed before the DEV-real runs began.

**Next step (iter #50, after the audit):** on a clean tree, run `CUDA_VISIBLE_DEVICES="" .venv/bin/python -B scripts/method_diag_fp_z2.py analyze --mode online` to produce RES-METHOD-DIAG-01. All 11 arms and all labels get reported whatever they show. The diagnostic does not choose between direction (A) and (B); that stays with the council and Artur.

I am not writing `PHASE_READY_FOR_AUDIT`: H-v1 was rejected, the diagnostic hasn't been analyzed yet, and the phase direction is still undecided.
