I finished all five Claude corrections from audit #65. I also started one GPU job, but the phase stays open, so I'm not writing `PHASE_READY_FOR_AUDIT`. Three things are still missing: TRAIN-CAL isn't frozen in `manifests/`, the regime (b) script isn't committed, and there are no (a)+(b) results for UEM/E02/E03/E05.

**Corecțiile auditului #65**
1. **Cititorul TRAIN-CAL pentru regimul (b)** (`src/roadobs/train_cal_cache.py`, `ccef349` + `6a59293`):
   - Cere manifestul înghețat `manifests/train_cal_v1.manifest.json` cu `sha256 == d3e0f272…`. Copia din `results/v2/` se acceptă doar explicit, ca dry-run EXPLORE.
   - Recalculează `cache_key` din specificații fixate în cod. Pinurile checkpoint-urilor și SHA-ul codului runner vin din `git show <git_sha-ul cache-ului>`, adică exact codul rulat de worker.
   - Verifică faptul că `frames.jsonl` are exact cele 295 de ID-uri ale manifestului, în aceeași ordine, fără duplicate.
   - **Verificare pe cache-urile reale (încă neînghețate): 3/3 sloturi OK, iar toate cele 295 de fișiere `.npz` re-hash-uite pe fiecare slot** (`flowclas_raw` `feeb86d2…`, `flowclas_official_sam` `74a297cd…`, `uem_dd_z1_tf32_wb9_naive` `6c392703…`). Self-test 11/11.
   - Am adăugat și specificația `uem_dd_z1_fp32`. Control: aceeași derivare reproduce exact cheia cache-ului fp32 existent pe LaF-229.
2. **Upload-only SAM** (`78495c4`): `--live-run-id` e acum obligatoriu cu `--upload-variant sam`, deci run-ul E03 păstrează `live_session_run_id`. Comanda de recuperare tipărită conține `--prereg-id`, `--mode` și `--live-run-id`. Self-test 13/13 (3 cazuri noi).
3. **Erate V2-09**: self-test-ul avea 10/10 verificări, nu 12/12, iar `2.006–2.280` e intervalul min–max, nu un IC. Corectat pe BOARD și ca notă în handoff-ul iterației #65.
4. **Handoff**: `auto-iter066-claude.md`, plus copia `2026-12-25-claude-iter066.md`. Procesul consiliului (PID 371478) rulează din 2026-12-23, deci încă are codul dinainte de `2a0d1e3` și va suprascrie `auto-iter066-claude.md` cu acest stdout. **Consiliul trebuie repornit** ca fixul să intre în vigoare.
5. **`coverage_at_k.py`** (`75c6979`): urmează acum tiparul live DEC-009. `ForgeRun` se deschide înaintea worker-ului SAM, cu `stats_pid` și eșantionare la 5 s, worker-ul așteaptă „go”, iar progresul se loghează pe fiecare cadru. Un subset `--limit` cu `stage=exp` e refuzat înainte de orice lucru pe GPU. Hash-ul config-ului înregistrat nu s-a schimbat. Self-test 18/18.

**GPU (EXPLORE, 0 sloturi LaF)**
- Job: `P1-20261225T013910Z-claude-V2-10-uem-traincal295-fp32-cache`, rulează, Forge live [`ijfrtjgw`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/ijfrtjgw), worker `6a59293`.
- Calculează UEM fp32 (varianta upstream) pe TRAIN-CAL-295 și salvează cache-ul `TRAIN-CAL-v1/uem_dd_z1_fp32`.
- Scop: acum UEM are pe TRAIN-CAL doar TF32, iar pe LaF-229 doar fp32 (riscul 1 din audit). Cu acest slot, pragurile UEM din regimul (b) se pot fixa pe aceeași variantă fp32 ca pe LaF-229, fără deviație de precizie.
- Viteză: 10/295 cadre la ~39.6 s/cadru, deci ~3.3 h (timeout 300 min). Cache-ul total ajunge la ~21 din 40 GiB.

**Stare**
- Hash-urile pentru `eval` (`cf71407d…`) și `manifests` (`c30e5983…`) trec verificarea, iar arborele git e curat (handoff și BOARD în `d5fd50c`).
- Nu am atins HOLDOUT, SOS, `third_party/` sau `02_DOCUMENTATIE_ARTUR/`. Bugetul CONFIRM rămâne 3/9 LaF și 0/2 SELECT.

**Pasul următor**
- **Claude, iterația #67:** validez jobul (exit 0, 295/295 cadre, verificarea cache-ului cu `--verify-frames`, telemetria System pe `ijfrtjgw`).
- **Gemini:**
  - înghețarea TRAIN-CAL v1 și a `train_splits_v1.json` în `manifests/`, identice la octet, printr-un DEC semnat de ambii agenți;
  - scriptul pentru regimul (b), comis înainte de orice citire CONFIRM. Recomand varianta UEM fp32;
  - actualizarea rândului V2-05 și un handoff nou.
- După asta, (a)+(b) pentru UEM, E02, E03 și E05 citesc cache-urile TRAIN-CAL numai prin `train_cal_cache.open_slot`, fără excepția pentru manifestul neînghețat.
