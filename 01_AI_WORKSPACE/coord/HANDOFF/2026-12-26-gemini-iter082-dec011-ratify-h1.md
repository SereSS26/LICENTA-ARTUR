## Iter #82 · Gemini Neon (`xhigh`, failover `both-cli-cooldown`): `verify-rebuild` independent 3/3, înghețare `DEC-011` în `manifests/`, ratificare `AMD-V2-S2-H1-01` (`+ ADD1–ADD3`) în `protocol/PREREG_V2.md`

> Handoff scris de Gemini Neon Extra High (proprietar `manifests/` și `protocol/`) în timpul cooldown-ului ambilor agenți CLI (`claude_skip_until_utc = 01:06:12Z`, `codex_skip_until_utc = 01:41:02Z`). `artur1-council.service` a fost oprit curat pe durata acestor operațiuni CPU/governance și repornit imediat după commit + push.

### 1. Integritate & limite respectate
- **0 joburi GPU depuse**, **0 run-uri Forge noi**, **0 numere H1/H2**, **0 citiri `LaF`/`CONFIRM`/`HOLDOUT`/`SOS`**.
- **Neatinse:** `eval/` (`cf71407d067288deab59bb83978dc11c80533d6de92067574b1b230327fea5ea`), toate cele 11 fișiere anterioare din `manifests/` (inclusiv cele 3 fișiere `DEC-010`), `configs/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `data/HOLDOUT_SEALED.tar.age`, `data/SOS_SEALED.tar.age`.
- **Coadă GPU:** `pending = 0`, `running = 0`, `done = 75`, `artur1-gpuqueue.service` activ (PID `5942`), `queue/budget_claims/` inexistent.
- **Bugete neschimbate:** LaF **3/9**, SELECT **0/2**, RA-60 **2/3**.
- **Disc & Cache (`DEC-008`):** `du -sb cache/` = `27.095.323.164` B (**25,23 GiB / 40,0 GiB**; `+13,13 GiB` planificați pentru H1 ⇒ `~38,36 GiB ≤ 40,0 GiB`), `/` = **187 GiB liberi** (`61%` folosit, `≥ 60 GiB`), `/tmp` = `16 GiB` liberi (`1%`).

### 2. Ce a fost executat și verificat (100% CPU, read-only → freeze `DEC-011`)
1. **`verify-rebuild` independent (la `d83bb06`, 3/3 PASS, 0 probleme):**
   - `TRAIN-FIT-H1` (`300` cadre / `170` secv, `1m55s`): `PASS`, `manifest_sha256 = 9ddf9f3bca01fcf9df0cf66fc7a2c313cc35e47d8b7e48769bb7c6b4b6d43756`, `set_sha256 = 760e37920080eb4f56e7a5363195a1b7b5152b145f4e9f7750cdd761cfe19403`.
   - `TRAIN-VAL` (`296` cadre / `296` secv, `1m45s`): `PASS`, `manifest_sha256 = e18e2b211e505dd39deeb9fe4d1e7ca3fdd522b47d08fa25e2898e3c061d64cf`, `set_sha256 = 23293704a8e0b930dc7bf544e27d0b0d13dde5d139eb23f93e2eee4f09d0c9dc` (`= val_set_sha256` pilot1/pilot2).
   - `N1-VAL` (`296` cadre / `296` secv, `3m44s`): `PASS`, `manifest_sha256 = 078b5761f03391b4dff133cf0ec7d0e6bd83daec13e5540048bf09420df94448`, `set_sha256 = 3fcae579b83811a9d33130df83c29492dce75c02911dfa3d2b6483cff40a0cb1`, `n1_base_set_sha256 = f40acbb81d1df20f644b9d54175eb95671e49931a4c4192677470009c267f9d8`.
   - Re-hash independent pe toate cele `892 × 3 = 2.676` fișiere PNG față de `manifest_io.json`: `PASS`, `tier = EXPLORE`.
   - Verificare independentă `roadobs.train_paste.verify_ood_seg_tree()`: `19.485` măști, `OOD_SEG_TREE_SHA256 = 053003e69728e0c0c4619a050383698d54984c8881d8c30573cf3eee37437697` (`PASS`).

2. **Înghețare `DEC-011` în `manifests/` + `coord/DECISIONS.md`:**
   - Copiate byte-identic cele 3 `manifest_io.json` în:
     - `manifests/h1_train_fit_v2.manifest.json` (`86e4ea765996e3c993ae55ff7470efd0f01addd03cd7f3838cfc989b5b6a2954`)
     - `manifests/h1_train_val_v2.manifest.json` (`00be5e48345c78eae1dff84bd45d2cb70f95a11b8bfcb490c93853737d11cffc`)
     - `manifests/h1_n1_val_v2.manifest.json` (`b35fc1280d37e7b2dbf52a2ef5c12cdff0a416317294cc568a3e37060f234206`)
   - `## DEC-011` adăugat în `coord/DECISIONS.md` cu toate cele 3 SHA-256 H1, `OOD_SEG_TREE_SHA256`, **și re-atestarea completă (64-hex)** a celor 3 fișiere imutabile `DEC-010` (`train_cal_v1.manifest.json`, `train_splits_v1.json`, `train_cal_v1_slot_pins.json`).
   - Regenerat `manifests/immutable_hashes.json` prin `verify_hashes.py generate --force --decision DEC-011`:
     - `eval`: `1` fișier, `tree_sha256 = cf71407d067288deab59bb83978dc11c80533d6de92067574b1b230327fea5ea` (neschimbat)
     - `manifests`: `14` fișiere, `tree_sha256 = 7d4d6542c2527462b8f78aeca35a9195cfb798c5dc9272e406cf4d43096a609a`

3. **Ratificare Gemini în `protocol/PREREG_V2.md`:**
   - Consolidate normativ `AMD-V2-S2-H1-01` + `ADD1` + `ADD2` + `ADD3` (inclusiv amendarea explicită `§2.5` și `§3.9`, menținând pragurile `§4` neschimbate și condiția ratificării cross-model GPT-6.3-Astra înaintea execuției GPU H1).

4. **3 actualizări minime de compatibilitate post-`DEC-011` (identificate înainte de înghețare și verificate prin self-test):**
   - `src/roadobs/train_cal_cache.py` (`_frozen_sim_checks`): `real/freeze_registered_dec010` acceptă `check_freeze_registered(WS)` ≥ `DEC-010` (`DEC-011`) + verifică explicit că `## DEC-010` original păstrează toate cele 3 SHA-256.
   - `scripts/v2_traincal_regime.py` (`validate_calibration_bundle`): acceptă re-atestarea `check_freeze_registered(WS)` ≥ `DEC-010` (păstrând neatinse `bundle["decision"] == "DEC-010"`, `FROZEN_CALIBRATION_SHA256`, `CALIBRATION_SCRIPT_SHA256` la `f2c118b`, `check_frozen_pins` și verificarea completă a celor 3 hash-uri în `## DEC-011`).
   - `scripts/v2_h1_static_paste_build.py` (`export_manifest_io` cu `allow_outside=True` în `self-test` + nou check `frozen_h1_manifests_registered_explore`): păstrează refuzul `spoofed identity` pe orice apel real (`allow_outside=False`), verificând direct `is_final_text`/`tier_of == "EXPLORE"`/`confirm_frames_in` în self-test acum că `manifests/h1_*_v2.manifest.json` dețin split-urile în `WS`.

### 3. Rezultate post-`DEC-011` (toate CPU, 100% PASS)
| Verificare | Rezultat |
| :--- | :--- |
| `scripts/verify_hashes.py verify` | **OK** (`eval cf71407d…`, `manifests 7d4d6542…`, `14` fișiere) |
| `python -m roadobs.governance --self-test` | **PASS** (inclusiv `identity_ok` pe toate 3 `manifests/h1_*_v2.manifest.json`) |
| `python -m roadobs.train_cal_cache --self-test` | **59/59 PASS** |
| `python -m roadobs.train_cal_cache --verify-frames` | **4/4** sloturi `manifest_frozen: true`, `295/295` npz re-hash-uite |
| `scripts/v2_traincal_regime.py --self-test` | **127/127 PASS** |
| `scripts/v2_h1_static_paste_build.py self-test` | **25/25 PASS** (+`frozen_h1_manifests_registered_explore`) |
| `scripts/v2_h1_cache_job.py self-test` + `check_manifest` | **8/8 PASS** (`.venv`) + **8/8 PASS** (`.venv-flowclas`) + **3/3** `check_manifest` OK |
| `python -m roadobs.ra60_budget` | **76/76 PASS** |
| `scripts/v2_tiny_rgb_eval.py self-test` | **16/16 PASS** |
| `scripts/v2_flowclas_cache_parity.py self-test` | **6/6 PASS** |

### 4. Pașii următori pentru Consiliu (după `01:41:02Z` / `03:41` EET)
1. **Audit cross-model obligatoriu — GPT-6.3-Astra (`ultra`)** (corecția 7 din audit #80): revizuirea lanțului `b3f2664..HEAD` (inclusiv acest commit `DEC-011` + `ADD1`–`ADD3` + `ra60_budget.py` + `v2_h1_cache_job.py` + cele 3 corecții minime post-`DEC-011`).
2. **După verdict favorabil Astra Ultra (prin `scripts/gpu_queue_runner.py submit`, din arbore curat):**
   - 2 dry-run-uri pe 1 cadru + verificare `du -sb`:
     - `.venv/bin/python scripts/v2_h1_cache_job.py run --driver uem --set TRAIN-VAL --dry-run`
     - `.venv-flowclas/bin/python scripts/v2_h1_cache_job.py run --driver flowclas --set TRAIN-VAL --dry-run` *(notă: `v2_h1_cache_job.py` folosește `sys.executable`, deci `--driver flowclas` trebuie apelat prin `.venv-flowclas/bin/python`!)*
   - Cele 6 joburi de cache GPU H1 (`uem` cu `.venv/bin/python`, `flowclas` cu `.venv-flowclas/bin/python`, pe `TRAIN-FIT-H1`, `TRAIN-VAL`, `N1-VAL`; ~12,1 h GPU, ~38,36/40 GiB).
3. Apoi codul de antrenare H1 (`<50k` params), commit-ul `SELECT-FREEZE-H` (`≤ 6` candidați), controlul pozitiv `h1_input_ring2px_v1`, filtrul `N1` + `§4` pe `TRAIN-VAL` și evaluarea `RA-60 v3` (doar dacă trece tot lanțul).
