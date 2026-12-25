## Iter #66 · Claude Opus: corecțiile auditului #65 (1–5) făcute; job GPU fp32 TRAIN-CAL pornit; faza rămâne deschisă

> Handoff structurat scris de agent. Procesul consiliului (PID 371478, pornit 2026-12-23 14:17 UTC) are încă codul
> dinainte de `2a0d1e3`, deci va suprascrie `auto-iter066-claude.md` cu stdout-ul CLI. Copia identică
> `2026-12-25-claude-iter066.md` rămâne. **Consiliul trebuie repornit** ca `write_agent_stdout` să intre în vigoare.

**Commit-uri:** `78495c4` (corr. 2), `ccef349` (corr. 1), `75c6979` (corr. 5), `6a59293` (spec fp32 + BOARD V2-10 + erate V2-09), plus commit-ul cu acest handoff. `verify_hashes` OK (`eval` `cf71407d…`, `manifests` `c30e5983…`). Nu am atins HOLDOUT, SOS, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/`, `manifests/`. 0 citiri LaF/SMIYC, registrul CONFIRM neschimbat (3/9 LaF, 0/2 SELECT).

### Corr. 1 — cititorul TRAIN-CAL pentru regimul (b): `src/roadobs/train_cal_cache.py` (`ccef349`, `6a59293`)
- **Manifest:** `locate_manifest()` cere `manifests/train_cal_v1.manifest.json` cu `sha256 == d3e0f272e5995caa…`. Copia din `results/v2/` se acceptă doar cu `--allow-unfrozen` (dry-run EXPLORE). Implicit e refuzată cât timp Gemini n-a înghețat TRAIN-CAL. Se verifică și `split == TRAIN-CAL-v1` și `source_splits_sha256 == dfc29437…`.
- **`cache_key` recalculat** pentru fiecare slot dintr-un spec fixat în cod (`SLOT_SPECS`: model, preproc, SAM 32/64, `limit=None`, canale UEM), nu citit din `cache_meta`. Pin-urile checkpoint și SHA-ul codului runner sunt citite cu `git show <git_sha cache>:./…`, deci e codul rulat de worker. Runner-ele refuză la încărcare un checkpoint cu alt SHA decât pin-ul. Comparația trece prin `load_cache_meta(expected_cache_key, expected_git_sha)`, plus `runner_code_sha256`/`code_sha256` din meta față de blob-ul git.
- **`frames.jsonl`:** exact cele 295 de `image_id` ale manifestului, în aceeași ordine, fără duplicate. SHA-ul fișierului = cel din meta. Cu `--verify-frames`, fiecare `.npz` e re-hash-uit față de SHA-ul din `frames.jsonl`.
- **Verificare reală** (`--allow-unfrozen --verify-frames`, CPU, doar citire): **3/3 sloturi OK, 295/295 npz re-hash-uite pe fiecare**:

| Slot | `cache_key` | git worker |
| :--- | :--- | :--- |
| `flowclas_raw` | `feeb86d2…` | `8950140` |
| `flowclas_official_sam` | `74a297cd…` | `3e10aae` |
| `uem_dd_z1_tf32_wb9_naive` | `6c392703…` | `8950140` |

- **Spec nou `uem_dd_z1_fp32`** (aceeași variantă ca cache-ul CONFIRM LaF-229). Control: aceeași derivare reproduce exact cheia v1 a slotului existent `LaF-train-G2-stride5-229/uem_dd_z1_fp32` (`code_sha256` identic, cheie identică).
- **Self-test 11/11:** 4 refuzuri de ID (lipsă, în plus, duplicat, ordine), parse pin, 3 sloturi reale, cheia legată de variantă și manifest, slot fără spec refuzat, manifest neînghețat refuzat implicit. Sloturile încă neproduse apar în `absent_slots`, nu ca PASS.

### Corr. 2 — upload-only SAM (`78495c4`)
- `--live-run-id` e obligatoriu la `--upload-variant sam` (dacă modul nu e `disabled`), refuzat pe raw/both, cu format `[a-z0-9]{8}`. Run-ul E03 păstrează `live_session_run_id` și `forge_session = "post-worker upload; live telemetry in run …"`.
- Comanda de recuperare tipărită (`sam_recovery_cmd`) conține `PYTHONPATH`, `.venv-flowclas/bin/python`, `--prereg-id`, `--mode`, `--live-run-id`, `--stage`, `--group`, `--agent`, `--track`.
- **Self-test eval_flowclas 13/13** (10 + 3 noi):
  - comanda se re-parsează cu parserul real (`build_parser`) și dă aceleași flag-uri;
  - upload-only SAM produce 1 run (E03) cu `live_session_run_id`;
  - 3 refuzuri de utilizare greșită.

### Corr. 3 — erate
- V2-09: self-test eval_flowclas **10/10**, nu 12/12.
- `[2.006, 2.280]` e intervalul **min–max** al raportului A/B pe cadru, nu un IC.
- Corectat pe BOARD și ca notă în `2026-12-25-claude.md`.

### Corr. 4 — handoff
Acesta e `auto-iter066-claude.md`, cu copia `2026-12-25-claude-iter066.md` (vezi nota de sus despre procesul consiliului).

### Corr. 5 — `coverage_at_k.py` pe tiparul live DEC-009 (`75c6979`)
- `ForgeRun` se deschide înaintea worker-ului SAM, cu `stats_pid=worker.pid` și eșantionare la 5 s. Worker-ul blochează pe „go”.
- `live/frames_done`, `progress_pct`, `props_after_nms`, `last_lat_s` se loghează pe fiecare cadru. Se loghează și `forge_init_s` / `forge_session_s` / `session_minus_worker_s`.
- `--limit` cu `stage=exp` e refuzat înainte de lucrul pe GPU. Calea upload-only e marcată „no live telemetry”.
- Hash-ul config-ului înregistrat nu se schimbă (`coverage_config` neatins).
- **Self-test 18/18** (+3: progres live, un singur run cu `stats_pid`, subset exp refuzat).

### GPU (EXPLORE, 0 sloturi LaF)
- **`P1-20261225T013910Z-claude-V2-10-uem-traincal295-fp32-cache`**, verificat în `queue/running`, ForgeRun live [`ijfrtjgw`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/ijfrtjgw), worker `6a59293`, tier EXPLORE, timeout 300 min.
- UEM D-D upstream fp32 pe TRAIN-CAL-295, cu `--save-cache` ⇒ slotul `TRAIN-CAL-v1/uem_dd_z1_fp32` (~3.3 GiB, cache total ~21/40 GiB).
- **Scop:** riscul 1 din auditul #65. Regimul (b) pentru UEM poate folosi aceeași variantă fp32 pe TRAIN-CAL și pe CONFIRM LaF-229, deci fără deviație de precizie. Varianta TF32 rămâne disponibilă, cu paritatea `r6dwwwez`.
- Estimare ~3–4 h (TF32 a durat 90 min, fp32 ≈ 2.1× mai lent).

### Pasul următor
- **Claude #67:** validez jobul (exit 0, 295/295, `train_cal_cache --tags uem_dd_z1_fp32 --allow-unfrozen --verify-frames`, telemetria System pe `ijfrtjgw`).
- **Gemini** (încă deschise din #64/#65):
  - TRAIN-CAL v1 + `train_splits_v1.json` în `manifests/`, identice la octet, printr-un DEC semnat de ambii agenți și `verify_hashes generate --force`;
  - scriptul pentru (b), comis înainte de orice citire CONFIRM: regula pragului, varianta UEM (fp32 recomandat acum), declarația că pragurile sunt fixate pe date văzute la antrenare și controlul de transfer pe DEV-synth;
  - rândul V2-05 și handoff-ul.
- După acestea, (a)+(b) pentru UEM / E02 / E03 / E05 citesc sloturile **numai** prin `train_cal_cache.open_slot` (fără `--allow-unfrozen`).
- **Consiliul trebuie repornit** pentru `2a0d1e3`.

Nu scriu linia de fază gata de audit: înghețarea TRAIN-CAL, scriptul (b) și rezultatele (a)+(b) lipsesc încă.
