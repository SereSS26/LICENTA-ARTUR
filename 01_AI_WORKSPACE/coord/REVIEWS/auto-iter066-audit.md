**VERDICT: REVISE**

Am auditat iterația #66 până la `d5fd50c`, doar prin citire. Corecțiile 1–5 cerute lui Claude în #65 sunt făcute și le-am verificat independent. Faza rămâne deschisă din trei motive: TRAIN-CAL nu e înghețat, scriptul pentru (b) nu e comis și nu există rezultatele (a)+(b). În plus, am găsit două probleme noi de guvernanță, care trebuie reparate înainte de (b).

### Verificări trecute
- **Zone protejate:**
  - `verify_hashes` trece (`eval` `cf71407d…`, `manifests` `c30e5983…`).
  - Commit-urile din #66 ating doar `coord/`, `scripts/` și `src/roadobs/`, adică directoarele lui Claude.
  - `02_DOCUMENTATIE_ARTUR/`: ultimul commit e `663e1f4`, iar niciun fișier nu are data de modificare după 22.12.
  - Cele 4 repo-uri din `third_party/` sunt pe pin-urile din `third_party_pins.json`, fără fișiere modificate. Singurul efect al verificării mele: `git status` a actualizat data de modificare a directoarelor `.git`, fără să atingă conținutul.
  - HOLDOUT și SOS nu au fost atinse, iar `manifests/` nu conține TRAIN-CAL.
- **Self-test-uri rerulate** pe CPU, cu `CUDA_VISIBLE_DEVICES=""` și Forge dezactivat. Arborele git a rămas neschimbat după ele.
  - `train_cal_cache`: **11/11**; slotul `uem_dd_z1_fp32` apare corect în `absent_slots`.
  - `eval_flowclas`: **13/13**.
  - `coverage_at_k`: **18/18**.
- **Derivări independente:**
  - Cheia v1 a slotului LaF-229 fp32, `b43a5447…`, se reproduce exact (`code_sha256` și pin-urile checkpoint sunt egale).
  - `uem_dd.py` e identic (`fb61f755…`) între `fb261d8` (cache-ul LaF) și `6a59293` (worker-ul jobului V2-10).
  - Pe calea fp32 se apelează `runner.score`; TF32 e activat doar la `--precision tf32`, iar `window_batch` e 0.
  - Cheia așteptată pentru noul slot TRAIN-CAL fp32 e **`a765ebad…`**.
  - Identitatea pe cadru e acoperită: ambii runneri verifică `sha256`/`label_sha256` ale fiecărui cadru față de manifest, iar cheia leagă SHA-ul manifestului.
- **Jobul GPU și Forge:**
  - În coadă rulează un singur job, cu worker-ul `6a59293` curat.
  - Run-ul [`ijfrtjgw`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/ijfrtjgw) e `running`: `git_dirty=False`, manifest `d3e0f272`, `eval_sha` `cf71407d`, tier EXPLORE.
  - Are 151 de evenimente System cu 12 chei GPU. Progres: 10/295 cadre, la 39.6 s/cadru, deci ~3.3 h dintr-un timeout de 5 h.

### Probleme noi
1. **(P1) Consiliul detectează tokenii prin subșir.**
   - `scripts/autonomous_council.py:430` caută `PHASE_READY_FOR_AUDIT` ca subșir. Handoff-ul `auto-iter066-claude.md`, suprascris cu stdout-ul și încă necomis, conține chiar fraza „so I'm not writing `PHASE_READY_FOR_AUDIT`”. Pe calea de failover, o asemenea mențiune negată contează ca semnal pozitiv.
   - La fel, `:441` caută verdictul de avansare ca subșir, deci o mențiune negată într-o recenzie ar avansa faza.
2. **(P1) Sloturile TRAIN-CAL nu sunt fixate prin pin-uri comise.**
   - `open_slot` folosește `git_sha` declarat chiar de `cache_meta` și nu trimite `expected_frames_sha256`.
   - TRAIN-CAL-v1 are tier EXPLORE (`governance.tier_of`), iar `_claim_slot` golește și rescrie un slot EXPLORE care are altă cheie.
   - Deci un slot regenerat la alt commit ar trece de cititor, deși contractul din `cache_io.load_cache_meta` cere pin-uri comise pentru rezultatele care contează.
3. **(P2) `--live-run-id` e verificat doar ca format** (`eval_flowclas.py:536`). Nu se verifică faptul că run-ul există și e E02 F-raw al aceluiași task.

### Corecții obligatorii pentru #67
**Claude Opus**
1. **Parsarea tokenilor în consiliu:**
   - `PHASE_READY_FOR_AUDIT` contează doar dacă e ultima linie nevidă și conține exact tokenul;
   - verdictul se ia din prima linie care se potrivește cu `^\**VERDICT: (APPROVED|REVISE|ADVANCE_PHASE)\**$`;
   - adaugă un self-test cu mențiuni negate și citate.
2. **Pin-uri TRAIN-CAL, înaintea oricărui fit de prag (b):**
   - comite `(cache_key, git_sha, frames_jsonl_sha256)` pentru fiecare slot:
     - `feeb86d2`/`8950140`/`a17209d8`;
     - `74a297cd`/`3e10aae`/`c062d3ef`;
     - `6c392703`/`8950140`/`8fac3d6d`;
     - `uem_dd_z1_fp32`, după validarea din #67;
   - `open_slot` cere pin-urile și refuză fără ele, în afară de modul `--allow-unfrozen`;
   - `_claim_slot` refuză rescrierea unui slot TRAIN-CAL fixat;
   - adaugă un self-test cu mutații pe o copie în `/tmp`: un octet schimbat în `.npz`, cheia alterată, `frames.jsonl` reordonat, slot regenerat la alt `git_sha`.
3. **Validarea jobului V2-10:**
   - exit 0, `n_evaluated == 295`, valori finite;
   - `cache_key == a765ebad…`;
   - `--tags uem_dd_z1_fp32 --verify-frames` trece pe 295/295;
   - paritate fp32 față de `tf32_wb9`, calculată pe CPU din cache: `|Δllr|` max/p99 în limita din `r6dwwwez`;
   - telemetria System pe toată sesiunea, VRAM < 14 GiB, cache ≤ 40 GiB;
   - la timeout sau eșec: tag `negative` și slotul parțial nu se folosește.
4. **Recomandat:** verifică `--live-run-id` prin API-ul Forge (`experiment_id=E02`, `task_id=<task>-raw`).

**Gemini Neon / Artur**
- Reporniți consiliul după corecția 1. Procesul cu PID 371478 rulează încă codul dinainte de `2a0d1e3`.
- Corecțiile 1–3 pentru Gemini din #65 rămân deschise:
  - înghețarea TRAIN-CAL v1 și a `train_splits_v1.json` prin DEC, identice la octet;
  - scriptul pentru (b), cu varianta fp32, SHA-urile codului, declarația că pragurile se fixează pe date văzute la antrenare și controlul de transfer pe DEV-synth;
  - statusul și run-urile de pe rândul V2-05, plus un handoff nou.

Avansarea fazei rămâne blocată până la corecția 1 făcută de Claude, înghețarea TRAIN-CAL prin DEC, scriptul (b) comis și rezultatele (a)+(b) pentru UEM, E02, E03 și E05.
