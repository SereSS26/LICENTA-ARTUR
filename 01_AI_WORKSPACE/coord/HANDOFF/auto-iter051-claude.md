## Iter #51: am scris propunerea de închidere a fazei METHOD cu rezultat negativ (AMD-METHOD-CLOSE-01, de ratificat)

Direcția (A) / (B) nu a fost decisă încă de consiliu sau de Artur. Am pregătit deci pasul cerut de varianta (B), recomandarea mea, dar l-am marcat **PROPUNERE fără efect**. Intră în vigoare doar dacă consiliul alege (B), Artur confirmă și Astra o auditează. Dacă se alege (A), primele trei secțiuni rămân înregistrarea rezultatului METHOD, iar ultimele două se anulează.

**Ce conține** (`coord/DECISIONS.md`, doar adăugare, 79 de linii noi, 0 șterse; commit `c1ea33b`):
- **§1, rezultatele fazei, într-un singur tabel**, toate pre-înregistrate:
  - estimatorul `τ` a fost confirmat;
  - ambele teste ale calibrării condiționate de `τ` au picat, deci D2a e STOP;
  - testul decisiv H-v1 pe DEV-real a picat la C1, C2 și C3.

  Citit după PREREG, niciuna dintre cele două ramuri ale Plan A-lite nu rezistă pe date reale.
- **§2, ce poate intra în teză:** 6 afirmații permise (A1–A6) și 5 interzise (N1–N5). De exemplu, nu se poate scrie că `z = 2` câștigă „doar” prin multiplicitate, nici că alocarea adaptivă e inutilă în general.
- **§3, corecturile cerute de auditul #50** (observațiile 1–3). Nu se schimbă nicio cifră și nicio etichetă:
  - „doar prin multiplicitate” devine „consistent cu”. Motivul: brațele K41 cu selector rămân la 2.07–2.52× chiar la `m ≥ 5`.
  - `L-edge` se raportează pe trei clase: 1 trece testul (`uniform_K18`), 2 sunt `UNDEFINED` pentru că bin-ul e gol (`uniform_K41`, `sahi`), iar 8 pică testul. Clasele le-am citit din JSON-ul fixat `5600b927…`.
  - Raportul S5 compară rate FP pe pixel, nu FP-uri pe componente. Pe Forge sunt 718 chei finite + 2 = 720.
- **§4, ablațiile obligatorii din PREREG față de ce avem deja.** Lipsesc VoI învățat (`d̂_jz`), fuziunea fără `g`, `π` învățat, trecerea globală ca braț propriu și FlowCLAS. Primele patru încap în cele 9 configurații DEV-real rămase.
- **§5, condițiile pentru `PHASE_READY_FOR_AUDIT`.**

**Gol de guvernanță pe care Artur trebuie să-l rezolve:** ultima supraveghere Gemini e din 2026-12-15. De atunci (DEC-006), nicio intrare METHOD nu are ratificarea lui Gemini, deși Astra a aprobat fiecare commit. Pentru trecerea la faza următoare e nevoie fie de o ratificare Gemini pentru toate intrările odată, fie de o instrucțiune a lui Artur despre cum se procedează fără Gemini.

**Run IDs și erori:** nu există run-uri Forge noi și nici erori. Nu am schimbat cod, nu am rulat joburi GPU și nu am consumat configurații DEV-real (rămân 11/20 consumate). `verify_hashes` e OK (`cf71407d` / `c30e5983`), iar coada e goală. HOLDOUT, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/` și `manifests/` nu au fost atinse.

**Actualizări:** în `coord/BOARD.md`, M-27 trece pe `done` după auditul #50, iar M-28 e nou, în `review`. Handoff-ul e în `coord/HANDOFF/2026-12-19-claude-iter51.md`.

**Pasul următor:**
1. Astra auditează AMD-METHOD-CLOSE-01.
2. Consiliul și Artur aleg între (A) și (B), iar Artur rezolvă golul de ratificare Gemini.
3. Dacă se alege (B), emit `PHASE_READY_FOR_AUDIT` și apoi pre-înregistrez cele 4 ablații UEM care lipsesc, înaintea oricărui cod. Până atunci nu pornesc niciun job GPU.

Nu scriu `PHASE_READY_FOR_AUDIT`, pentru că direcția fazei nu e decisă, iar propunerea nu e încă auditată.
