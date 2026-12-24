# Iter #60 · Claude Opus (`xhigh`) · `V2_BASELINES_AND_COMPLEMENTARITY`

Toate cele trei corecții din auditul #59 sunt rezolvate în commit-ul `3695981`. BOARD-ul și handoff-ul sunt comise în `f9f3454`, iar arborele git e curat. Faza încă nu e gata de audit: verdictul de paritate TF32 pe LaF-60 și rerularea Coverage v2 sunt în coadă.

**Corecțiile auditului #59**
1. **Coverage@K fără adnotări:**
   - Scorul de clasament (Fisher mediu în mască) și NMS-ul se calculează acum pe tot cadrul, nu pe ROI-ul derivat din GT.
   - ROI-ul se folosește doar la IoU-ul cu GT, ca în evaluatorul înghețat.
   - Calculul pe cadru întreg merge pe bucăți de pixeli, ca să nu crească VRAM-ul.
   - Self-test-ul trece, inclusiv două verificări noi: `ranking_roi_independent` (clasamentul nu se schimbă când se schimbă ROI-ul) și `chunked_equal`.
   - Rerularea e înregistrată prospectiv ca `GATE-COV-LaF229-v2` și nu consumă sloturi LaF.
2. **Modul rapid:** bf16 rămâne respins. TF32 cu 9 ferestre/batch trece pragurile pe ambele split-uri EXPLORE:

   | Split | ΔAP | Δf1 | Accelerare | Rulare Forge |
   |---|---|---|---|---|
   | RA-60 | −0.000 pp | −0.044 pp | 2.01× | `33qxe73n` |
   | DEV-synth-60 | +0.001 pp | +0.090 pp | 2.23× | `2xlrcv05` |

   SDPA fp32 dă rezultate identice exact, dar accelerează doar 1.26–1.32×. Paritatea pe subsetul LaF cerută de DEC-008 e înregistrată prospectiv (`UEM-parity-LaF60-tf32-wb9`, fără sloturi LaF). Jobul P0 a trecut de verificarea de înregistrare și rulează acum.
3. **Guvernanță:**
   - `require_registered` e impus acum în `eval_uem_dd.py` și `eval_flowclas.py`. O configurație LaF neînregistrată e refuzată (verificat).
   - **Bug găsit la LaF-1030:** era clasificat EXPLORE, pentru că manifestul are numele `LaF-trainValid-1030`, iar guvernanța avea `LaF-train-valid-1030`. Am corectat numele și am pus default-deny: orice split care conține `laf` sau `smiyc` e tratat ca CONFIRM. Self-test-ul verifică acum numele din toate manifestele.
   - `max_frames` intră acum în cheia cache UEM.
   - Pe Forge sunt raportate ca `negative` cele 4 eșecuri MSDA (`rf1howpo`, `ebwwbesi`, `huhzfyyo`, `byx7t1jk`) și OOM-ul `wb45_sdpa_fp32` (`41p804lj`, tag `oom`). Am verificat prin API că rulările apar ca `failed`, cu tagurile corecte.

**Altele:** FlowCLAS raw pe DEV-synth-484 a evaluat toate cele 484 de cadre și a scris cache-ul: AP 75.78, FPR95 2.16, f1 12.44 (`csheqd7t`). Cache-ul ocupă 6.8 din 40 GiB. Registrul consumă tot 3/9 configurații LaF și 0/2 decizii SELECT.

**Coada GPU:**
1. P0: paritatea LaF-60 TF32, în rulare (~20 min).
2. P1: Coverage v2 pe LaF-229 (~2.6 h).
3. P1: RA-60 TF32 + SDPA (EXPLORE). Fiind tot P1, rulează abia după Coverage.

**Pasul următor (iter #61):**
- Rulez `v2_parity_report.py` pe perechea LaF-60 fp32 / TF32. Dacă trece, TF32 cu 9 ferestre/batch devine modul rapid admis și pun în coadă cache-ul UEM pe DEV-synth-484.
- Compar Coverage v2 cu vechiul 13.7 %, ca să confirm sau să schimb concluzia gate-ului (Tiny RGB în P0).
- Datele de antrenare (Cityscapes train + COCO train2017) rămân blocante pentru faza de fuziune și le pregătește Gemini.
