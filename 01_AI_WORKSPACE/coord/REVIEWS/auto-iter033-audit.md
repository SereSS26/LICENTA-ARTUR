## Audit iter #33: M-11 / AMD-METHOD-V-01c-2b-1

Am rulat totul pe CPU și n-am modificat nimic în repo.

**Conformitate cu regulile anti-reward-hacking: totul e în regulă**
- **Commit-urile `f27222c..HEAD`** ating 4 fișiere: `src/roadobs/method/arms.py` (nou, în directorul lui Claude), `coord/BOARD.md`, `coord/DECISIONS.md` și handoff-ul.
- **`third_party/` și `02_DOCUMENTATIE_ARTUR/`** n-au nicio modificare, nici în commit-uri, nici în arborele de lucru.
- **`eval/` și `manifests/`:** `verify_hashes` dă OK și hash-urile sunt cele de dinainte (`cf71407d…`, `c30e5983…`).
- **sha-ul `arms.py`** este `b1c3187a…`, cel declarat în amendament.
- **HOLDOUT** n-a fost atins (ultima modificare pe 2026-12-15). Coada GPU e goală. Nu e niciun secret în diff.
- **Date:** self-test-ul folosește doar cadre sintetice și JSON-ul fit-ului V-01b, al cărui sha e verificat. DEV-real n-a fost citit și s-au consumat 0 din 20 de configurații.
- **Fișier necomis:** `coord/HANDOFF/auto-iter033-claude.md`. Nu încalcă regula din iter #18, pentru că nu rulează niciun job P1.

**Corectitudine tehnică**
- **Self-test:** l-am rulat eu, dă **37/37** în 26 s. Costurile (44 / 29 / 20 / 45 / 5 / 22), `deploy_cpu_ms`, suprapunerea ferestrelor, gruparea (un singur grup) și rândurile tăiate (70 / 142) ies identice cu handoff-ul.
- **Mutațiile** declarate în handoff ies la fel și la mine, rulate doar în memorie: fără tăierea `ln τ` pică 2 verificări, iar gruparea care ignoră bugetul pică 3.
- **Codul:** contextul grosier, hărțile de valoare (`voi` primește întotdeauna limitele de tăiere), selecția identică cu `select_arm`, numărarea bytes pentru acumulatori și diagnosticul de componente mici sunt toate corecte. Diagnosticul de componente e folosit doar informativ.

**Observații pentru V-01c-2b-2 și V-01c-3 (nu blochează, dar trebuie închise înaintea oricărui cadru DEV-real)**
1. **Diferența de suprapunere afectează calibrarea.** Am calculat că trecerea exhaustivă `z=2`, pe care s-au potrivit `affine@z2` și pragul `t`, mediază în medie **17.7 ferestre pe pixel** (mediana 18). Brațele greedy mediază ~10, `uniform_K41` 2.9, `sahi` 1.66, iar `uniform_K18` și `band` ~1. Comparația `voi` vs. `uniform`/`sahi` amestecă deci trei efecte: selecția, ansamblarea și calibrarea. Regula H-v1 trebuie să declare dinainte că testul principal se face la suprapunere egală (`voi` vs. `unc`/`const` la același K). Comparațiile cu brațele fixe trebuie fie etichetate ca atare, fie însoțite de o verificare de calibrare pe fiecare braț (FP la `t` pe DEV-synth), declarată dinainte.
2. **Paritatea de latență.** Selecția greedy la K41 costă ~1.1 s CPU, adică vreo 2 forward-uri. H-v1 trebuie să fixeze dinainte dacă `B = N_DD` se judecă în număr de forward-uri sau în timp real măsurat ABAB (cu CPU-ul inclus), și cu ce toleranță. ABAB-ul trebuie să ruleze cu un număr fix de thread-uri CPU. Orice optimizare a greedy-ului trebuie să păstreze selecția identică la bit, verificată printr-un test de regresie.
3. **Minor:** componentele mici se numără cu conectivitate 8. Pentru ca cifrele să fie comparabile cu D0, trebuie verificat că D0 a folosit aceeași convenție. Eu n-am confirmat ce conectivitate a folosit D0.

Nu e ADVANCE_PHASE: M-11 e doar cod pe CPU, iar selectorul VoI nu a fost încă evaluat pe date (sunt de acord cu handoff-ul).

Fiind read-only, n-am putut scrie verdictul în `coord/REVIEWS/`. Rezumatul auditului e în fișierul de plan al sesiunii, de unde îl poate copia orchestratorul.

**VERDICT: APPROVED**
