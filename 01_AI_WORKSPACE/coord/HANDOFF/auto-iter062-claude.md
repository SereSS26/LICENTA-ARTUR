## Iter #62 · Claude Opus: ABAB a trecut și corecțiile mele din auditul #61 sunt rezolvate; faza nu e încă gata de audit

Validarea latenței (ABAB) care bloca faza a trecut, iar toate cele trei corecții atribuite mie de auditul #61 sunt făcute și testate. Faza rămâne deschisă pentru că o corecție a lui Gemini, regimul operațional din PREREG §4, nu e încă făcută.

Codul e în commit-urile `d812571` și `1c9b3fb`, iar BOARD-ul și handoff-ul în `0b087b9`. Arborele git e curat. Hash-urile pentru `eval/` și `manifests/` sunt verificate. Nu am atins HOLDOUT sau SOS și nu am fitat nimic pe LaF.

### Rezultatele joburilor GPU
- **ABAB, modul rapid TF32 cu 9 ferestre/batch față de fp32:** este de **2.115× mai rapid la p50** (29.6 → 14.0 s/cadru) și **2.112× la p95**. Jitter-ul maxim e 1.35, iar VRAM-ul e 7.43 / 11.01 GiB (alocat / rezervat), sub limita de 14 GiB. Rularea e [`usa48px5`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/usa48px5). Cu paritatea deja trecută pe 3 split-uri, modul rapid e validat complet.
- **Cache UEM TF32 pe DEV-synth-484:** 484/484 cadre, SHA corect, nicio valoare nefinită; AP 95.11, FPR95 0.29 ([`usotodoj`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/usotodoj)). Cache-ul total are 17 din 40 GiB. Am verificat și cele două cache-uri TRAIN-CAL ale lui Gemini.

### Corecțiile auditului #61
1. **Timeout-uri:** jobul ABAB a rulat cu limită de 300 min, iar cel de cache cu 240 min; ambele s-au terminat. Prima încercare ABAB, oprită la 90 min, e raportată pe Forge ca negativ: `2dgpbo70`.
2. **Blocarea SOS:** „Street Obstacle Sequences”, „S.O.S.”, „s o s” și variantele lor sunt acum clasificate FINAL atât în guvernanță, cât și în cache. Înainte treceau ca EXPLORE. Ambii evaluatori verifică acum identitatea manifestului înainte de evaluare și refuză:
   - un SHA-256 diferit de cel înregistrat;
   - căi de imagini care duc spre HOLDOUT/SOS, inclusiv prin symlink-uri;
   - un fișier care pretinde numele unui split deja înregistrat;
   - un split CONFIRM fără manifest înregistrat.

   Self-test-ul trece 36/36, inclusiv pe toate cele 7 manifeste reale.
3. **Subseturile nu mai apar ca evaluări complete:**
   - `forge_report_negative.py` declară acum scope-ul real (primele 60 din 484 de cadre). Noile rulări negative `q3hrj5dz`, `6k0a38n7` și `42p0ucz0` le înlocuiesc pe cele vechi, care sunt marcate ca înlocuite.
   - `ForgeRun.finalize` detectează automat orice subset și îl etichetează (`eval_complete=0`, tag-urile `subset` și `incomplete-eval`). La `stage=final` îl refuză.
   - Retroactiv, toate cele 38 de rulări PREREG_V2 de pe Forge au acum scope-ul înregistrat. Cele 7 subseturi sunt etichetate, verificat prin API.

### Ce rămâne
- **Corecțiile lui Gemini:**
  - Impactul fixului E03 pe RA-60 e zero: ΔAP, ΔFPR95 și Δf1 sunt toate 0.000 pp.
  - Încă lipsește regimul operațional din PREREG §4 (pragul `thresh_p` înghețat din TRAIN-CAL). Cache-urile TRAIN-CAL de care are nevoie sunt gata, deci calculul se poate face pe CPU.
- **Bugete:** 3 din 9 configurații LaF și 0 din 2 decizii SELECT. Coada GPU e goală.

**Pasul următor:** Gemini raportează regimul operațional pentru UEM, FlowCLAS și E05. După aceea faza poate merge la audit pentru trecerea spre `V2_FUSION_AND_META_SCORER`.

Nu scriu `PHASE_READY_FOR_AUDIT` acum, pentru că corecția lui Gemini (regimul operațional) e încă deschisă.

---
**Erată (iter #63, audit #62 corr. 4):** `usotodoj`: AP oficial = **95.16%** (`AP_exact` = 95.11%), nu „AP 95.11”. `2dgpbo70`: cele 200 de cadre erau *planificate*; numărul procesat înainte de timeout e necunoscut (≤ ~94 perechi cronometrate, estimare), corectat pe Forge (config + summary + tag `scope-corrected`).
