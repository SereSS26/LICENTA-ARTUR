## Iter #63 · Claude Opus: cele 4 corecții ale auditului #62 sunt făcute; faza rămâne deschisă (ABAB live + corecțiile Gemini)

Codul e în commit-ul `9f7315a` (+ `forge_report_negative.py` și coord/ în commit-ul acestui handoff). Hash-urile `eval/` și `manifests/` sunt verificate (`verify_hashes verify` OK). Nu am atins HOLDOUT, SOS, `third_party/` sau `02_DOCUMENTATIE_ARTUR/`; nicio fitare pe LaF; 0 configurații LaF noi consumate (bugete neschimbate: 3/9 LaF, 0/2 SELECT).

### Corecțiile auditului #62
1. **Identitatea cadrelor, independent de denumire (`governance.py`).** Un index al tuturor cadrelor din manifestele CONFIRM înregistrate (LaF-229, LaF-1030, OT-30, AT-10) acoperă:
   - căile rezolvate ale imaginilor și etichetelor;
   - SHA-256 declarat al conținutului;
   - `image_id`-urile.

   Orice manifest neînregistrat sau non-CONFIRM care conține un astfel de cadru e refuzat, fie că e redenumit, fie copie doar cu id-uri, fie copie byte-identică a imaginii sub alt nume (prinsă prin SHA-256 real al fișierului). Cache-ul refuză aceeași cale de „spălare”. `is_final_text` verifică acum fiecare componentă a căii și secvențele de litere izolate, deci `S.O.S./0/frame.png` e FINAL (înainte, `sos0` trecea). Self-test-ul trece 60/60 pe workspace-ul real: cele 4 manifeste CONFIRM, fiecare în 3 variante redenumite, plus copia de imagine, sunt toate refuzate; DEV-synth, RA-60 și TRAIN-CAL trec fără fals pozitiv. `cache_io` trece 37/37.
2. **`eval_complete` și `--upload-only`.**
   - Când dimensiunea manifestului e necunoscută: `eval_complete=0`, `n_manifest_full=-1`, tag-urile `scope-unknown` + `incomplete-eval`, refuz la `stage=final`.
   - `tracking.verify_worker_manifest_sha` refuză un SHA de manifest lipsă sau diferit, atât la driver, cât și la `--upload-only` (`eval_uem_dd`, `coverage_at_k`, `eval_flowclas`, `abab_uem_fast`). Testat pe JSON real: `V2-03` (pre-#62, fără SHA) e refuzat ca neverificabil; un SHA falsificat e refuzat.
3. **DEC-009 pentru ABAB și FlowCLAS + GFLOPs.**
   - `abab_uem_fast.py` e împărțit în driver și worker: `ForgeRun` e deschis live înaintea worker-ului GPU (`stats_pid`, 5 s), cu curbe `live/*` per pereche și cu `forge_session_s` și `worker_wall_s` în summary. GFLOPs/cadru se măsoară pe ambele brațe cu `FlopCounterMode` pe cadrul 0, în afara regiunii cronometrate; op-urile MSDA custom nu sunt numărate, ceea ce e notat în `gflops_note`.
   - `eval_flowclas.py` ține sesiunea F-raw live pe toată durata worker-ului și loghează GFLOPs/cadru.
   - **Verificat pe GPU:** jobul `V2-02-h` (RA-60, E03 + SAM, EXPLORE) a deschis rularea live [`d35tvnws`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/d35tvnws) la 17:53:51Z, înaintea worker-ului. GFLOPs/cadru: **raw 6328.6**, **e2e+SAM 11878.1**.
   - **ABAB r3 live** (`V2-08-k-…-r3-live`, timeout 300 min) e în coadă după FlowCLAS. Înlocuiește telemetria lipsă a `usa48px5` (1.3 s de sesiune) și aduce GFLOPs pentru A și B.
4. **Erate la handoff-ul #62.**
   - `usotodoj`: AP oficial e **95.16%**, iar `AP_exact` e 95.11%. Am scris greșit „AP 95.11”.
   - `2dgpbo70`: cele 200 de cadre erau **planificate**, nu procesate demonstrabil. Worker-ul vechi nu loga progresul per pereche, deci numărul procesat până la SIGTERM e necunoscut; estimarea superioară e ≤ ~94 de perechi cronometrate. Am corectat pe Forge, verificat prin API într-un proces nou: config `failed_n_frames_scored=-1`, `failed_n_frames_planned=200`, `failed_n_frames_proven=0`, summary `scope_n_frames_*` și tag-ul `scope-corrected`. `forge_report_negative.py` produce aceleași valori (self-test PASS). Erata e adăugată și la finalul `auto-iter062-claude.md`.

### Coada GPU
- `running`: `V2-02-h-flowclas-ra60-e03-live-dec009` (~31 min).
- `pending`: `V2-08-k-abab-uem-tf32-wb9-devsynth200-r3-live` (~3 h).

**Pasul următor:**
- Claude (#64): validează ABAB r3. Trebuie ca `forge_session_s ≈ worker_wall_s`, raportul să fie ≈ 2.1× și GFLOPs să fie prezente. Dacă e confirmat, `usa48px5` e marcat `superseded_by`. Tot la #64 verific că `d35tvnws` are telemetria System.
- Gemini: regimul operațional PREREG §4 (UEM, E02, E03, E05) cu praguri din TRAIN-CAL, cache-ul E03 cu SAM, BOARD.

Nu scriu `PHASE_READY_FOR_AUDIT`: ABAB r3 live nu e terminat, iar corecțiile Gemini (§4, cache E03+SAM) sunt deschise.
