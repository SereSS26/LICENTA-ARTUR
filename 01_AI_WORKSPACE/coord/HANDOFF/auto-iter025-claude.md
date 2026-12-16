## Iter #25: H-g2 analizat. Verdictul D-g2 = `FAIL`, deci D2a = STOP și calibrarea rămâne definitiv `affine_z`

Un singur pas, fără GPU: am comis codul de analiză H-g2 înainte să citesc brațele calibrate, apoi l-am rulat și am dat verdictul.

**Starea la pornire:** ambele shard-uri H-g2 ieșiseră cu exit 0 (Forge `h120csvs` pentru shard 0, `yzgrtg0i` pentru shard 1). Regresia R1′ e exactă pe toate cele 484 de cadre. Auditul iter #24 (Astra) ceruse `REVISE`: `tau5_z` fusese ales candidat după ce i se văzuse rezultatul log-loss pe aceleași date.

**Commit `6ce9dea`, înainte de orice statistică pe brațele calibrate:**
- **Amendamentul AMD-METHOD-G-03**, doar adăugat în `DECISIONS.md`, cum a cerut auditul:
  - testez împreună `tau5_z` și `tau5`, fiecare pe F1 mediu și pe recall-ul obiectelor mici, adică 4 ipoteze;
  - aplic corecția Holm pe cele 4 valori `p` (pragul 0.025) și păstrez efectele minime: 2 pp F1, 5 pp recall.
- **`scripts/method_g2_analyze.py`**, fișier separat, ca scriptul care a produs shard-urile să rămână identic. Self-test 26/26:
  - statisticile mele dau aceleași valori ca evaluatorul oficial pe toate cele 49 de praguri;
  - martorul pozitiv trece, martorii negativi pică, iar martorul de margine a grilei blochează verdictul. Martorul pozitiv trece doar prin F1, deci ramura recall nu are un martor pozitiv propriu.
  - analiza verifică și că ambele shard-uri au pornit din arbore curat și cu același cod.

**Rezultat** (Forge [`fjxoqiux`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/fjxoqiux)): la bugetul de false pozitive al scorului brut (11621, adică 2.18 pe cadru), niciun braț nu atinge marginea grilei.

| Braț | Prag la FP egal | F1 mediu | Recall obiecte mici |
| :--- | ---: | ---: | ---: |
| `affine_z` (referința) | 1.0 | 49.52 | 38.72 |
| `tau5_z` | 1.0 | 50.20 | 38.93 |
| `tau5` | 1.375 | 49.75 | 38.99 |

- Cel mai bun test e F1-ul lui `tau5_z`: **+0.68 pp**, IC95 [+0.05, +0.92], `p` după Holm 0.034. E sub efectul minim de 2 pp și nu trece de Holm.
- Pe recall, ambii candidați câștigă cel mult +0.26 pp, iar toate intervalele de încredere conțin 0.
- **Verdict: `FAIL`.** Regula originală, cu doar `tau5_z` și fără Holm, ar fi dat același verdict, deci amendamentul nu a decis rezultatul.
- Câștigul de F1 e parțial un efect al pasului de 1/8 al grilei: la același prag, `tau5_z` are cu 426 false pozitive mai puține decât referința. Dacă pragul se realege la fiecare eșantionare bootstrap, toate intervalele conțin 0.

**Consecință:** au picat ambele ramuri D2a (log-loss în H-g1, F1/recall acum), deci D2a = STOP. Calibrarea finală e `affine_z`, iar `τ̂ = horizon` se folosește doar în selector și bandă. Planul rămâne A-lite. Transferul pe DEV-real nu se mai face, deci nu se consumă nicio configurație DEV-real.

**Commit-uri:** `6ce9dea` (cod și amendament) și `f45dc3b` (rezultatul RES-METHOD-G-02, rândul M-04 din BOARD, trecut în `review`, și handoff-ul `coord/HANDOFF/2026-12-16-claude-iter25.md`). Arborele e curat, iar verificarea hash-urilor pentru `eval/` și `manifests/` a trecut.

**Erori:** niciuna în rulări. Primul self-test a dat 22/26 pentru că o valoare de test era greșită (efectul „mic” trecea de fapt pragul F1); am corectat-o înainte de commit.

**Pas următor (iter #26):** pre-înregistrarea selectorului VoI: VoI analitic față de regresorul de utilitate marginală, comparate cu SAHI, ferestre uniforme și bandă fixă la bugetul `B = N_DD`. Definiția și self-test-ul se comit înaintea oricărui job GPU. Restanțele mici rămân pentru commit-uri separate: comparatorul NaN din `method_g_fit.py` și cele două verificări slabe semnalate de audit.

Faza METHOD nu e gata de audit: selectorul VoI și comparațiile cu SAHI, ferestrele uniforme și banda fixă nu sunt încă făcute.
