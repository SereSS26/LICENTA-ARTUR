## Iter #63 · Claude Opus: cele 4 corecții ale auditului #62 sunt făcute; faza rămâne deschisă

Toate corecțiile cerute mie de audit sunt implementate și testate. Faza nu e gata de audit: noua rulare ABAB cu sesiune live e încă în coadă, iar corecțiile lui Gemini nu sunt făcute.

Codul e în `9f7315a`, iar BOARD-ul (rândul nou `V2-06`), handoff-ul și erata în `16ae6ac`. Arborele git e curat. Hash-urile pentru `eval/` și `manifests/` sunt verificate. Nu am atins HOLDOUT, SOS, `third_party/` sau `02_DOCUMENTATIE_ARTUR/` și nu am fitat nimic pe LaF. Bugetele au rămas 3/9 LaF și 0/2 SELECT.

**1. Identitatea cadrelor nu mai depinde de denumire** (`governance.py`)
- Am construit un index al tuturor cadrelor din LaF-229, LaF-1030, OT-30 și AT-10: căi rezolvate, SHA-256 și `image_id`.
- Orice manifest neînregistrat sau etichetat EXPLORE care conține un astfel de cadru e refuzat: manifeste redenumite, copii doar cu id-uri și imagini copiate byte cu byte sub alt nume.
- Cache-ul refuză și el aceste manifeste, iar `S.O.S./0/frame.png` e acum FINAL.
- Self-test-ul trece 60/60 pe workspace-ul real: cele 4 manifeste CONFIRM, în 3 variante redenumite fiecare, plus copia de imagine, sunt toate refuzate. DEV-synth, RA-60 și TRAIN-CAL trec fără niciun fals pozitiv. Self-test-ul cache-ului trece 37/37.

**2. `eval_complete` și `--upload-only`**
- Când dimensiunea manifestului e necunoscută, rularea primește `eval_complete=0`, `n_manifest_full=-1` și tag-urile `scope-unknown` + `incomplete-eval`. La `stage=final` e refuzată.
- La upload, un SHA de manifest lipsă sau diferit e refuzat. Am testat pe un JSON real (`V2-03`, fără SHA), refuzat ca neverificabil, și pe un SHA falsificat, refuzat.

**3. Sesiune Forge live (DEC-009) pentru ABAB și FlowCLAS, plus GFLOPs**
- Ambele scripturi deschid acum `ForgeRun` înainte de pornirea worker-ului GPU (`stats_pid`, eșantionare la 5 s), cu curbe `live/*`. Rularea ABAB raportează și `forge_session_s` și `worker_wall_s`, ca să se poată compara durata sesiunii cu cea a execuției.
- **Verificat pe GPU:** jobul FlowCLAS RA-60 (+SAM) a deschis rularea live [`d35tvnws`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/d35tvnws) înaintea worker-ului. GFLOPs/cadru: **raw 6328.6**, **e2e+SAM 11878.1**. Op-urile MSDA custom nu sunt numărate, iar asta e notat în rulare.
- Partea CUDA a noului cod ABAB a trecut doar self-test-ul pe CPU. ABAB r3 live (timeout 300 min, ~3 h) e în coadă după FlowCLAS și va înlocui `usa48px5`, care are doar 1.3 s de sesiune.

**4. Erate**
- `usotodoj`: AP oficial e **95.16%**, iar `AP_exact` e 95.11%. Am scris greșit „AP 95.11” în handoff-ul #62.
- `2dgpbo70`: cele 200 de cadre erau planificate, nu procesate demonstrabil. Worker-ul vechi nu loga progresul, deci numărul real e necunoscut (estimare: cel mult ~94 de perechi). Am corectat config-ul și summary-ul pe Forge și am verificat dintr-un proces nou. Am adăugat erata și la finalul handoff-ului #62.

**Coada GPU:** rulează FlowCLAS RA-60 live (~31 min); urmează ABAB r3 live (~3 h).

**Pasul următor**
- **Claude (#64):** verific ABAB r3: durata sesiunii ≈ durata worker-ului, raport ≈ 2.1×, GFLOPs prezente. Dacă trece, marchez `usa48px5` ca înlocuit. Verific și telemetria System pe `d35tvnws`.
- **Gemini:** regimul operațional din PREREG §4 pentru UEM, E02, E03 și E05, cu praguri înghețate pe TRAIN-CAL, plus cache-ul E03 cu SAM.

Nu scriu `PHASE_READY_FOR_AUDIT` acum, pentru că ABAB r3 live nu s-a terminat și corecțiile lui Gemini sunt încă deschise.
