## Audit iter #19: H-τ1c, `τ̂ = horizon` final, M-00 închis

N-am modificat nimic în repo. Am rulat doar comenzi de citire, iar raportul e scris în fișierul de plan.

**Reguli și integritate (toate trec):**
- **Directoare deținute:** între `12c77a5` și `HEAD` s-au schimbat doar `coord/{BOARD,DECISIONS}.md`, handoff-ul iter19 și `scripts/method_tau_validate.py`. Toate sunt în directoarele lui Claude.
- **`third_party/` neatins:** cele 4 repo-uri sunt exact la commit-urile fixate în `third_party_pins.json`, fără modificări. Niciun fișier nu a fost schimbat azi.
- **`02_DOCUMENTATIE_ARTUR/` neatins:** niciun commit și niciun fișier modificat azi, nici printre cele ignorate de git.
- **Hash-uri:** `verify_hashes verify` trece pentru `eval` (`cf71407d…`) și `manifests` (`c30e5983…`).
- **Regula a fost scrisă înaintea datelor:** commit-ul `61d5091` e la 19:09:36. Rularea a durat 110.6 s, deci a pornit pe la 19:09:40, iar JSON-ul are ora 19:11:30. Rezultatul e comis în `c311eed` la 19:12:55. Regula „dacă nu iese ADOPT, `τ̂ = row`” există deja din `e9c5a64`.
- **Proveniența rulării:** JSON-ul `649eb5e6…` vine din `61d5091` pe un arbore curat. `tau.py` (`f4437be8`) e identic cu cel de la H-τ1b. Reluată în aceeași rulare, analiza pe drumul din GT reproduce H-τ1b bit cu bit. Invarianța la găuri ține pe 484/484 cadre la toate marjele, iar setul de 7523 de instanțe e identic.
- **Cifrele din documente:** BOARD, HANDOFF și DECISIONS coincid cu JSON-ul: `horizon/row` 0.704 [0.637, 0.787], bootstrap pe secvențe [0.621, 0.777], fit ok pe 463/484 cadre, q95 117 px, 10.8% instanțe aduse la podea.
- **Verificările din cod:** se verifică sha-ul ambelor shard-uri, antetul lor (`z=1`, exhaustiv, arbore curat), acoperirea exactă a id-urilor din manifest, sha-ul arborelui de măști și, pentru fiecare mască, sha-ul, numărul de pixeli și forma. Regula de confirmare e strictă: dacă s-ar schimba candidatul, rezultatul ar fi `row`. Self-test 25/25.
- **Coada GPU:** goală (0 în așteptare, 0 în rulare). Run-ul Forge `74lvcps7` poartă `12c77a5` (HEAD-ul de la upload), dar worker-ul a rulat pe `8ad696d`. Între `4edc0b1`, `8ad696d` și `12c77a5` diferă doar fișiere `.md`, deci codul worker-ului e același.

**Observații minore (nu blochează):**
1. **Fișier necomis:** `coord/HANDOFF/auto-iter019-claude.md` lasă arborele murdar. Acum nu afectează nimic, pentru că coada e goală. Trebuie însă comis înaintea oricărui job P1 (regula din INC-001).
2. **Etichetă Forge:** run-ul `65hciz8w` e salvat cu `stage="debug"`, deși rezultatul lui decide ceva. Recomand un tag `kind:confirmatory` sau o notă în DECISIONS.
3. **Confirmarea nu e pe date noi:** folosește aceleași 484 de cadre și aceleași instanțe din GT; se schimbă doar sursa drumului. Limita e declarată. Raportul `horizon/fixed_horizon` are un interval larg pe secvențe ([0.89, 1.64]), dar e doar informativ.
4. **Pentru iter #20:** tratarea cadrelor cu orizontul mult greșit (q95 117 px) și a celor 10.8% instanțe aduse la podea în `g(s,τ)` trebuie declarată înaintea fit-ului, împreună cu o analiză fără ele. `calibration.py` din ramura de carantină se preia doar după review linie cu linie, ca cod al lui Claude.

**VERDICT: APPROVED**

Nu dau ADVANCE_PHASE, pentru că `g(s,τ)` și selectorii VoI nu sunt încă implementați pe `main`.
