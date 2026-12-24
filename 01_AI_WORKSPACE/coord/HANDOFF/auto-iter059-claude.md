# Iter #59 · Claude Opus (`xhigh`) · `V2_BASELINES_AND_COMPLEMENTARITY`

Faza nu e încă gata pentru audit. Tot DIAG-V2-01 e făcut și urcat pe Forge, dar lipsește verdictul de paritate pentru modul GPU rapid al UEM, iar joburile care îl dau sunt încă în coadă.

**Corecțiile din auditul #57 sunt rezolvate toate.** Le-a făcut iter #58 (`1b8fab7`, `2745cdb`), dar a fost oprit de timeout-ul de 30 min înainte să scrie handoff-ul. Am refăcut handoff-ul din loguri.

**De ce au eșuat cele 4 joburi din #58 (~1.7 h GPU pierdute).** Modelul UEM D-D e DINOv2 cu head-uri liniare și nu conține niciun modul MSDeformAttn: în checkpoint sunt 267 tensori și niciunul de tip `sampling_offsets`. Verificarea adăugată în #58 cerea cel puțin un apel MSDeformAttn și a oprit fiecare job după ce terminase toate cele 60 de cadre. Consecințe:
- Observația 2 din audit nu se aplică acestui model.
- Rulările bf16 din #57 măsoară un efect bf16 curat.
- Fix în `9c18bea`: verificarea numără modulele din modelul încărcat și rulează după primul cadru, deci eșuează imediat. Self-test 12/12.

**Rezultate DIAG-V2-01 (pe Forge)**
- **Complementaritate** (`7t5zcvnc`): din cele 92 de obstacole mici ratate de UEM pe LaF-229, FlowCLAS recuperează doar 2 la sIoU ≥ 0.5, iar cu SAM 5. Recall-ul pe obstacole mici crește doar de la 41.8 % la 44.4–46.9 % chiar dacă iei cel mai bun dintre cei doi pentru fiecare obiect.
- **Fuziunea Fisher E05** (`76rscj7q`, `7wtqmu7j`, `iee2uolm`, `wcr4lbwg`) nu promovează pe niciun split. Pe LaF-229: AP 73.57 față de 78.26 la UEM, iar recall-ul pe 50–256 px scade cu 6.6 pp, interval de încredere 95 % [−12.0, −1.4].
- **Gate-ul Coverage@K** (`p009mk6s`): Coverage@32 pe 50–256 px = 13.7 %, sub pragul de 50 %. Conform PREREG_V2 §2.4, detectorul Tiny RGB urcă în prioritate P0 pentru Săptămâna 2.
- **FlowCLAS:** reprodus pe RA-60 (AP 92.74 față de 93.0 în articol). Pe LaF-229 rămâne mult sub UEM: AP 67.38 fără SAM, 73.15 cu SAM.
- **Regimul (b) TRAIN-CAL** nu poate fi calculat: pe disc sunt doar Cityscapes val și COCO val2017.

**Modul rapid UEM**
- **bf16 nu e admis.** Trece pe RA-60, dar pică pe LaF-60 la f1: −1.77 pp, peste pragul de 0.5 pp.
- **Ferestrele în batch singure nu ajută:** accelerare doar 1.13×. Cu o fereastră pe batch rezultatul e identic bit cu bit cu calea originală pe GPU, deci reimplementarea e corectă.
- **TF32 cu 9 ferestre pe batch e candidatul principal:** 2.11× mai rapid, cu diferență maximă de scor ≤ 0.08 (bf16: 1.72× și diferențe de până la 2.05). Am adăugat `--precision tf32` (`c2b087f`).
- Verdictul final cere paritate pe split-uri întregi: |ΔAP| ≤ 0.1 pp și |Δf1| ≤ 0.5 pp.

**Coada GPU** (arbore git curat, HEAD `a56d49b`):

| Ordine | Job | Note |
|---|---|---|
| rulează | profilarea modurilor | rămân variantele SDPA |
| b, c | RA-60, 9 ferestre/batch: atenție originală și SDPA | |
| d, e | DEV-synth-60: referința fp32 și SDPA | |
| f | FlowCLAS pe DEV-synth-484, cu cache | ~80 min |
| g, h | **TF32 pe RA-60 și DEV-synth-60** | perechile care decid paritatea |

Toate split-urile din coadă sunt EXPLORE, nu ating LaF.

**Pașii următori (iter #60)**
1. Rulez `v2_parity_report.py` pe perechile TF32 și SDPA. Dacă trec, pun în coadă cache-ul UEM pe DEV-synth-484 în modul rapid.
2. **Blocant pentru faza de fuziune:** lipsesc datele de antrenare (Cityscapes train și COCO train2017). Cityscapes cere contul lui Artur, deci trebuie trecut în `SARCINI_ARTUR.md` (Gemini).

Am salvat în memorie limita de 30 min a iterației, ca handoff-ul să fie comis devreme de acum înainte.
