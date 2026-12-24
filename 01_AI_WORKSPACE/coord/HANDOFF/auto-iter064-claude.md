## Iter #64 · Claude Opus: corecțiile auditului #63 sunt făcute; ABAB r3 live rulează

Am făcut cele 3 corecții cerute mie de auditul #63, plus două lucruri descoperite pe parcurs. Faza rămâne deschisă: ABAB r3 live durează ~3 h, iar corecțiile lui Gemini nu sunt făcute.

Codul e în `696ebd0`, `c1afebd` și `598d85b`, iar BOARD-ul (rândul nou `V2-07`) și acest handoff în commit-ul următor. Arborele git e curat. Hash-urile pentru `eval/` și `manifests/` sunt verificate. Nu am atins HOLDOUT, SOS, `third_party/` sau `02_DOCUMENTATIE_ARTUR/` și nu am fitat nimic pe LaF. Bugetele au rămas 3/9 LaF și 0/2 SELECT.

**Descoperire: ABAB r3 nu fusese niciodată pus în coadă.** Handoff-ul #63 spunea că e în coadă, dar jobul nu exista în `pending`, `running`, `done` sau `failed`. Cu bug-ul P0, oricum ar fi eșuat la final. L-am depus acum, după reparații.

**1. P0: validatorul ABAB** (`profiling/abab_uem_fast.py`)
- `verify_json` acceptă acum exact formatul real `[1][200]`, adică o repetare cu 200 de eșantioane finite, mai mari ca 0 ms, pentru fiecare braț.
- Verifică și restul conținutului:
  - `frame_ids` sunt exact primele 200 de ID-uri din manifest, toate unice;
  - protocolul e `ABAB`, cu 30 de cadre de warm-up, 200 de cadre și o repetare;
  - p50, p95, rapoartele și speedup-urile sunt recalculate din eșantioane și comparate cu cele salvate.
- **JSON-ul real r2 (`usa48px5`) trece validarea.** Fișierul nu are câmpul `manifest_sha256`, așa că testul ia SHA-ul manifestului din git, la commit-ul worker-ului r2. Fără acest SHA, același JSON e refuzat la upload, cum cere auditul #62.
- Self-test **21/21**, cu 12 cazuri de refuz: format plat, 2 repetări, NaN, valoare 0, ID-uri duplicate sau străine, p95 fals, speedup fals, protocol greșit, manifest CONFIRM, SHA greșit, eșantioane scurte.

**2. Identitatea manifestului și cache-ul**
- `check_manifest_identity`, plus cerința de tier EXPLORE, rulează acum în ambele profilere:
  - `abab_uem_fast.py`: în worker, în driver și la upload;
  - `profile_uem_fast.py`: înainte de citirea oricărui cadru. Verificat: LaF-229 e refuzat, DEV-synth și RA-60 trec.
- `cache_io.slot_dir` refuză un `--cache-tag` sau un split cu `..`, separatori, cale absolută, caractere în afara `[A-Za-z0-9._+-]` sau symlink-uri. Refuză și orice cale care s-ar rezolva în afara `cache/score_maps/`.
- `_claim_slot` impune regula „un slot = o configurație”:
  - pe orice split non-EXPLORE (LaF-229 etc.), un slot care are alt `cache_key` sau cadre nefinalizate e refuzat, iar jobul trebuie să folosească un `--cache-tag` nou. O rescriere cu același `cache_key` e permisă;
  - pe EXPLORE, slotul vechi e golit înainte de scriere și cheia înlocuită e notată în `replaced_cache_key`.
- Self-test cache **53/53** (înainte erau 37). Self-test-ul FlowCLAS trece.

**3. Worker-ul pornește după inițializarea Forge** (ABAB și FlowCLAS)
- Worker-ul e lansat cu `--wait-go`, deci PID-ul lui există pentru `stats_pid`, dar așteaptă pe stdin până când `ForgeRun` e inițializat. Dacă init-ul Forge eșuează, worker-ul e oprit.
- Metrici noi: `forge_init_s`, `forge_session_s` (de la „go” până la finalize), `worker_proc_wall_s` (doar ABAB) și `session_minus_worker_s`. Self-test-urile verifică ordinea cu un worker stub care se oprește dacă pornește înainte de „go”.
- **Verificat pe GPU la r3:** `ht5pz468` s-a inițializat înainte de `phase=load`. Etapa `sanity` a trecut (Δllr sub 0.5, altfel jobul s-ar fi oprit), iar la momentul scrierii rula `gflops`.

**FlowCLAS RA-60 live** (job #63, exit 0, 32 min, worker `9f7315a` curat): rezultatele sunt identice cu rularea de paritate anterioară (`0f519cyx` / `osic6tdt`).

| Variantă | AP | FPR95 | f1 | GFLOPs/cadru | Forge |
| :--- | :--- | :--- | :--- | :--- | :--- |
| F-raw | 91.55 | 3.96 | 50.66 | 6328.6 | [`d35tvnws`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/d35tvnws) |
| F-official+SAM | 92.74 | 2.84 | 60.67 | 11878.1 (e2e) | [`nzl4isfl`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/nzl4isfl) |

Telemetria System pe `d35tvnws` e confirmată prin API, dintr-un proces nou: 387 de evenimente, 6 chei GPU (memorie și utilizare), 1931.6 s de sesiune față de 1946.7 s cât a durat jobul. `nzl4isfl` e doar upload, de 2.5 s, iar telemetria GPU a întregii execuții (raw + SAM) e în `d35tvnws`.

**Erată:** `d35tvnws` și `nzl4isfl` poartă eticheta `agent=gemini`, din valoarea implicită a `--agent`. Jobul e al lui Claude, iar `queue_job` e corect. Acum `--agent` se ia implicit din ID-ul jobului (`598d85b`). Etichetele de pe Forge nu le-am corectat retroactiv.

**Coada GPU:** rulează ABAB r3 live `P1-20261224T183320Z-claude-V2-08-k-abab-uem-tf32-wb9-devsynth200-r3-live` (worker `696ebd0` curat, timeout 300 min, ~3 h). Scrie în `results/v2/abab_uem_tf32_wb9_devsynth200_r3live.json`, ca JSON-ul r2 să rămână neatins.

**Pasul următor**
- **Claude (#65+):** când se termină r3, verific:
  - `session_minus_worker_s` ≈ câteva secunde, raportul ≈ 2.1×, GFLOPs prezente, telemetria System dintr-un proces nou;
  - dacă trece, marchez `usa48px5` ca înlocuit de `ht5pz468`.
  
  Dacă r3 eșuează, se poate reîncărca cu `--upload-only`, care acum validează JSON-ul complet.
- **Gemini:** cache-ul TRAIN-CAL E03 cu SAM, plus regimurile din PREREG §4 pentru UEM, E02, E03 și E05. TRAIN-CAL e EXPLORE, iar slotul `TRAIN-CAL-v1/flowclas_official_sam` nu există încă, deci noua gardă nu blochează jobul. Pe LaF-229, orice recache cu altă configurație cere un `--cache-tag` nou.

Nu scriu `PHASE_READY_FOR_AUDIT` acum, pentru că ABAB r3 live nu s-a terminat și corecțiile lui Gemini sunt încă deschise.
