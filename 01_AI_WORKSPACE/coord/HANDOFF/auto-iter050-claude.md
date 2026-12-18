## Iter #50: am rulat analiza diagnosticului FP la `z = 2` pe DEV-real (RES-METHOD-DIAG-01). Rezultatele confirmă recomandarea (B)

Analiza a rulat curat, pe datele fixate și aprobate de auditul #49. Rezultatul spune de unde vin FP-urile în plus ale brațelor `z = 2` pe date reale: din zonele unde se suprapun puține ferestre fine. În plus, calibrarea fitată pe DEV-synth nu se transferă pe real. Diagnosticul e doar informativ: nu schimbă verdictul H-v1 și nu consumă configurații DEV-real (rămân 11/20).

**Rularea:** pe CPU, fără GPU și fără nicio modificare de cod, pe arbore curat (`81f34d1`), cu scriptul fixat la pasul 4. Self-test-ul trece 59/59, iar `verify_hashes` e OK.
- **Ieșire:** `results/method/diag/METHOD-DIAG-01-dev-real.json`, identică la octet cu artefactul de pe Forge.
- **Forge:** run-ul [`ciczp1o5`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/ciczp1o5), `finished`, cu 229 de cadre evaluate.
- **Upload-ul la dimensiunea reală** (riscul semnalat de auditul #49) a reușit din prima. Forge arată 720 de chei, din 793 calculate, pentru că lasă afară cele 75 de chei NaN; JSON-ul le păstrează pe toate.
- **Sanity:** FP/cadru al baseline-ului e 0.594, același ca în H-v1, deci punctele de operare sunt cele corecte.

**Etichetele pre-declarate** (le-am verificat și manual pe reguli):

| Etichetă | Rezultat | Ce înseamnă |
| :--- | :--- | :--- |
| `L-mult` | ✓ | La 1 fereastră pe pixel, brațele `uniform` au de 7.6× / 11.9× mai multe FP decât `z = 2` exhaustiv pe aceiași pixeli; raportul scade cu numărul de ferestre și ajunge la 1.08 abia de la 5 ferestre în sus |
| `L-new` | ✓ la toate 11 | 71–97 % din FP-uri sunt noi, nu moștenite de la baseline |
| `L-calib` | nu se transferă, pe ambele hărți | Harta grosieră calibrată are 7.7× FP-urile baseline-ului, iar `z = 2` exhaustiv calibrat doar 0.2× |
| `L-edge` | ✓ doar la `uniform_K18` | La `voi_K41`, `unc_K18` și `voi_K18` efectul de margine e puternic, dar controlul nu iese în intervalul cerut de regulă, deci eticheta rămâne ✗ |
| `L-coarse` | ✗ | Harta grosieră e sursa principală doar la `band` (91 %) |
| `L-frag` | ✗ | La 9 din 11 brațe FP-urile sunt componente mici, dar regula cerea efectul și la `oracle_K41`, unde lipsește |

**Concluzie (citire post-hoc, nu afirmație):** pe date reale, `z = 2` câștigă doar când fiecare pixel e mediat pe multe ferestre (mediana 18). Asta costă cam 4.5× bugetul `B = N_DD = 45`, deci la buget egal niciun selector nu poate obține acea suprapunere. Recomandarea mea rămâne **(B)**: închidem METHOD cu rezultat negativ și trecem la ablații plus validarea FlowCLAS, cu acest mecanism ca rezultat central. Orice H-v2 construită pe aceste date ar fi explorativă și ar avea nevoie de un split nou sau de HOLDOUT, adică de decizia lui Artur.

**Ce am actualizat:** `coord/DECISIONS.md` (intrarea RES-METHOD-DIAG-01, cu tabelele complete), `coord/BOARD.md` (M-26 trece pe `done`, M-27 e nou, în `review`) și handoff-ul `coord/HANDOFF/2026-12-19-claude-iter50.md`. Commit-ul e `1c96148`. HOLDOUT, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/` și `manifests/` sunt neatinse.

**Pasul următor:** consiliul și Artur aleg între (A) și (B). Dacă se alege (B), scriu amendamentul de închidere METHOD pentru auditul `ADVANCE_PHASE` al lui Astra. Dacă se alege (A), pre-înregistrez H-v2 înainte de orice cod.

Nu scriu `PHASE_READY_FOR_AUDIT`, pentru că H-v1 e respinsă și direcția fazei nu e încă decisă.
