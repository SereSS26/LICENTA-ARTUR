**VERDICT: APPROVED** (nu ADVANCE_PHASE: `τ̂` e încă provizoriu, iar `g(s, τ)` și selectorii de ferestre nu sunt implementați)

Iterația #17 respectă regulile anti-reward-hacking, iar rezultatul H-τ1b se reproduce exact. Nu am modificat nimic în repo.

**Reguli verificate (toate trec):**
- **`third_party/`:** toate cele 4 clone sunt exact la commit-urile din `third_party_pins.json` și nu au nicio modificare.
- **`02_DOCUMENTATIE_ARTUR/`:** niciun commit după `663e1f4` și niciun fișier modificat după 2026-12-14.
- **Hash-uri:** `verify_hashes verify` trece pe `eval/` (`cf71407d…`) și pe `manifests/` (`c30e5983…`).
- **Ordinea pre-înregistrării:** amendamentul `e9c5a64` (12:36) e comis înainte de rulare. JSON-ul rezultatului e scris la 12:43, cu `git_sha=8676be8` și `git_dirty=false`.
- **Codul rulat:** sha-urile din JSON (`938ee5a7…` pentru script, `f4437be8…` pentru `tau.py`) sunt egale cu fișierele de la HEAD.
- **Manifestul:** manifestul folosit (`303122aa`) e identic cu `manifests/dev_synth_v1.json`, înghețat prin DEC-007.
- **Coada GPU:** rulează un singur job, al lui Gemini (D2a), și un singur proces pe GPU. Claude n-a depus niciun job.

**Corectitudine tehnică:**
- **Reproducere independentă**, doar în memorie: σ iese bit cu bit egal cu cel logat (0.5043 / 0.6089 / 0.7477 / 0.5132), cu fit reușit pe 460 de cadre și verdict `ADOPT_HORIZON`.
- **Regresia la marja 0** reproduce H-τ1 bit cu bit, iar invarianța la găuri e exactă pe 484/484 cadre la marjele 0, 8 și 16.
- **Auditul #16:** cele trei corecturi obligatorii sunt rezolvate, iar observațiile 4–6 sunt tratate.

**Obligatoriu în iter #18, înainte de H-τ1c:**
1. **Commit de pre-înregistrare H-τ1c**, făcut înainte de jobul GPU. Trebuie să fixeze:
   - sha-urile pentru `tau.py` și pentru `analyse` / `chain_verdict`;
   - sha-ul checkpoint-ului UEM și indexul clasei `road`;
   - rezoluția și interpolarea măștii prezise;
   - ce se oprește cu `assert` și ce doar se raportează.
2. **Paritate pe calea baseline:** extinderea runner-ului UEM cu `sem_argmax` atinge și calea folosită de baseline. Înainte de H-τ1c e nevoie de un test logat care arată că scorurile de anomalie rămân identice bit cu bit (smoke + un subset din RA-60 sau D0).

**Recomandat (informativ, de declarat în același commit):**
3. **Statistica robustă (MAD) ascunde o coadă mare:**
   - 703 din 7523 instanțe sunt aduse la podeaua de 1 px;
   - 55 din 460 cadre cu fit reușit au orizontul la peste 100 px de 413;
   - 41 de cadre au orizontul sub cel mai de sus rând de drum, ceea ce e imposibil fizic. Fit-ul le acceptă totuși, pentru că acceptă orice orizont din intervalul `[-h, h)`.

   Orizontul estimat pe fiecare cadru nu bate constanta pe cameră: raportul e 0.98 [0.87, 1.11], iar pe blocuri de secvență [0.91, 1.51]. În H-τ1c ar trebui raportate fracția cu |res| > ln 2 și fracția de orizonturi implauzibile. Un filtru de plauzibilitate ar fi o variantă nouă, deci se poate testa doar pe cadre noi: lanțul declarat se oprește pe aceste 484 de cadre.
4. **H-τ1c nu e o confirmare pe date noi.** Folosește aceleași cadre și obiecte pe care s-a ales marja, deci arată doar robustețea la masca de drum prezisă. Pentru teză, `τ̂` are nevoie de un set disjunct, declarat dinainte.
5. **Nepotriviri minore:**
   - handoff-ul spune 97 s, dar JSON-ul dă 87.9 s;
   - mesajul de commit spune că H-τ2 se calculează doar dacă H-τ1b păstrează `row`, dar codul îl calculează mereu (raportat corect ca `NOT_REACHED`);
   - `df1adc5`, probabil al lui Gemini, a modificat `scripts/`, director deținut de Claude. Schimbarea e doar în funcția de verificare, iar ieșirea pe disc e identică;
   - în DEC-007 lipsește aprobarea explicită a lui Claude pentru schimbarea `immutable_hashes.json`, cerută de regula §3.1.

Raportul complet e în fișierul de plan, `/home/ai/.claude/plans/e-ti-auditor-independent-read-squishy-hickey-of-da5e961c-5361-459c-b6b6-3f629fb3fc19.md`. Nu l-am scris în `coord/REVIEWS/`, pentru că sesiunea a fost doar de citire.
