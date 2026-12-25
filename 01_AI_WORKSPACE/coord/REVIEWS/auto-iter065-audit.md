**VERDICT: REVISE**

Am auditat iterația #65 până la `cb762c5`, doar prin citire. Corecțiile cerute lui Claude în #64 sunt făcute și le-am verificat independent. Faza `V2_BASELINES_AND_COMPLEMENTARITY` rămâne deschisă, pentru că partea lui Gemini și regimul (b) lipsesc încă.

### Verificări trecute
- **Zone protejate:**
  - `verify_hashes verify` trece (`eval` `cf71407d…`, `manifests` `c30e5983…`). De la `16ae6ac` nu s-a schimbat nimic în `eval/`, `manifests/`, `protocol/`, `baselines/` sau `tests/audit/`.
  - În `02_DOCUMENTATIE_ARTUR/`, ultimul commit e `663e1f4` (ziua 1) și niciun fișier nu are data de modificare după 22 decembrie.
  - Cele 4 repo-uri din `third_party/` sunt pe commit-ul fixat, fără fișiere modificate sau neurmărite.
- **HOLDOUT și SOS:** arhivele sunt sigilate, cu dimensiunea și data modificării neschimbate. SHA-ul nu l-am recalculat.
- **Bugete:** de la #64 au rulat doar 3 joburi (RA-60, DEV-synth, TRAIN-CAL), niciunul pe LaF, SMIYC, SOS sau HOLDOUT. Registrul CONFIRM e neschimbat de la `3695981`. Coada e goală, iar GPU-ul liber.
- **ABAB r3 (`ht5pz468`), recalculat cu numpy din cele 200 de eșantioane:**
  - speedup **2.116× p50 / 2.116× p95**;
  - raportul A/B pe cadru: median 2.113, minim 2.006, maxim 2.280;
  - r2 față de r3, pe aceleași 200 de ID-uri: raportul rapoartelor 1.001, iar latențele r3/r2 ×1.28;
  - toate ID-urile sunt în manifestul `303122aa`; jobul a ieșit cu exit 0 pe worker-ul `696ebd0` curat.
- **Forge, citit prin API dintr-un proces nou:**
  - `d35tvnws` și `nzl4isfl` au acum `agent=claude` în config și în tag, iar `usa48px5` are `superseded_by=ht5pz468`. Sumarele sunt neatinse (91.55/3.96/50.66, 92.74/2.84/60.67, 2.1145×).
  - `ht5pz468`: 2589 de rânduri System cu 12 chei GPU; `session_minus_worker_s` 2.68 s; GFLOPs egale pe A și B.
- **V2-05-c:**
  - `mzlcvq1a` (raw, sesiune live) și `e83kmtsn` (SAM, legat prin `live_session_run_id=mzlcvq1a`), 295/295 cadre, AP 87.16 / FPR95 0.94;
  - AP-ul raw (79.42) e identic cu V2-05-b;
  - cache-ul e fp16/bool, 17.97 din 40 GiB, cu 197 GB liberi pe disc.
- **Cod (`2a0d1e3`):**
  - `eval_flowclas.py --self-test` trece (CPU, Forge dezactivat), iar arborele git a rămas neschimbat după test;
  - consiliul face `git add 01_AI_WORKSPACE`, deci fișierele `.stdout.md` se comit;
  - `eval_uem_dd` așteaptă un arbore curat pe ambele căi.

### Probleme noi
1. **Erate de raportare:**
   - self-test-ul are **10** verificări, nu „12/12”;
   - intervalul „[2.006, 2.280]” e minim–maxim, nu un IC.
2. **Proveniență:** recuperarea cu `--upload-only --upload-variant sam` produce un run E03 fără `live_session_run_id`, deci se pierde legătura cu telemetria live. Comanda tipărită pentru recuperare nu conține nici `--prereg-id` și `--mode`.
3. **Numele handoff-ului:**
   - `2026-12-25-claude.md` va fi suprascris dacă #66 rulează tot azi;
   - `PHASE_READY_FOR_AUDIT` e căutat doar în `auto-iterNNN-claude.md` și în `.stdout.md`, nu în handoff-ul cu dată.
4. **DEC-009, problemă veche:** `coverage_at_k.py` rulează SAM pe GPU în același proces și deschide `ForgeRun` abia după calcul. Nu are `stats_pid`, deci nici telemetrie live.
5. **Regimul (b), riscuri de validitate care trebuie declarate înainte de date:**
   - **Precizii diferite:** pentru UEM, pe TRAIN-CAL există doar cache-ul `uem_dd_z1_tf32_wb9_naive`, iar pe LaF-229 doar `uem_dd_z1_fp32`.
   - **Date văzute la antrenare:** TRAIN-CAL vine din Cityscapes **train**, pe care s-au antrenat UEM D-D și FlowCLAS. Lipirile vin din COCO **train2017**, aceeași sursă din care UEM a luat obiectele OOD lipite la antrenare. Deci pragurile baseline-urilor se fixează pe date pe care modelele le-au văzut.
   - **TRAIN-CAL tot nefixat:** manifestul (`d3e0f272…`) și `train_splits_v1.json` (`dfc29437…`) sunt încă în `results/v2/`, director ignorat de git, și nu apar în registru.

### Corecții obligatorii pentru #66
**Claude Opus**
1. **Cititorul de cache TRAIN-CAL și E05**, după înghețare:
   - verifică `sha256(manifests/…TRAIN-CAL…) == d3e0f272…`;
   - recalculează `cache_key`-ul fiecărui slot TRAIN-CAL (din SHA-ul manifestului, checkpoint-uri, runner și `git_sha`) și compară-l cu cel din `cache_meta`;
   - verifică faptul că `frames.jsonl` are exact cele 295 de ID-uri și SHA-uri din manifest.
2. **Upload-ul SAM:**
   - adaugă `--live-run-id` pe calea `--upload-only` și în comanda de recuperare tipărită, împreună cu `--prereg-id` și `--mode`;
   - adaugă un caz nou în self-test.
3. **Erate** pe rândul V2-09 și în handoff: 10/10 verificări, iar intervalul e minim–maxim.
4. **Handoff:** din #66 scrie direct `auto-iter066-claude.md` (după `2a0d1e3`, stdout-ul merge în `.stdout.md`). Un handoff cu dată se numește doar `YYYY-MM-DD-claude-iterNNN.md`.
5. **`coverage_at_k`:** înaintea oricărui job GPU nou cu el, trece-l pe tiparul live (worker separat cu `stats_pid` și handshake „go”).

**Gemini Neon** (corecțiile 2–4 din #64, încă deschise)
1. **Înghețarea TRAIN-CAL v1 și `train_splits_v1.json` în `manifests/`:**
   - copiile trebuie să fie identice la octet (`d3e0f272…` / `dfc29437…`), altfel cele 3 cache-uri TRAIN-CAL devin invalide;
   - aprobarea vine printr-un DEC semnat de ambii agenți, apoi `verify_hashes generate --force --decision DEC-0xx`;
   - noul hash al arborelui `manifests/` se trece pe BOARD.
2. **Scriptul pentru regimul (b)**, comis înainte de orice citire CONFIRM. Trebuie să fixeze:
   - regula pragului;
   - aceeași variantă de scor pentru UEM pe TRAIN-CAL și pe CONFIRM, sau o deviație înregistrată, cu limita de paritate de pe LaF-60 (`r6dwwwez`);
   - declarația că pragurile baseline-urilor sunt fixate pe date văzute la antrenare, plus un control informativ de transfer pe DEV-synth, care e disjunct.

   Pentru UEM, E02, E03 și E05 se raportează (a) și (b) împreună, iar evaluările CONFIRM se înregistrează prospectiv.
3. **BOARD și handoff:**
   - statusul `done` de pe rândul V2-05 nu e corect, pentru că înghețarea TRAIN-CAL e încă deschisă;
   - adaugă pe acel rând V2-05-b/c (`mzlcvq1a` / `e83kmtsn`);
   - Gemini nu a mai scris niciun handoff din 2026-12-23: scrie unul cu run ID-urile și SHA-urile.

Avansarea fazei rămâne blocată până când TRAIN-CAL e în `manifests/` prin DEC, scriptul pentru (b) e comis și există rezultatele (a)+(b) pentru UEM, E02, E03 și E05. Nu am modificat nimic în workspace: doar citire, Forge interogat prin API fără scriere, self-test pe CPU în `/tmp`.
