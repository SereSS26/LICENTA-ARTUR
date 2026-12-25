## Iter #79: am rezolvat corecțiile auditului #78. H1 n-a pornit încă pe GPU

Am lucrat pe directiva `auto-iter078-audit.md` (`REVISE`). Am rulat 0 joburi GPU, n-am creat run-uri Forge noi și nu există încă niciun număr H1/H2. N-am citit LaF, CONFIRM, HOLDOUT sau SOS. `verify_hashes` dă OK, iar arborele git e curat după cele 3 commit-uri: `84a5136`, `53f33f3`, `fa3ab59`. Bugetele au rămas neschimbate: LaF 3/9, SELECT 0/2, RA-60 2/3.

**Corecțiile din cod (1, 2, 5):** am scris un modul comun nou, `src/roadobs/ra60_budget.py`. Self-test-ul lui trece 34/34. Îl apelează `v2_tiny_rgb_eval` (15/15) și `v2_traincal_regime` (127/127), iar evaluatorul H1/H2 va trebui să-l apeleze.
- **Registrul RA-60:** fiecare intrare trebuie să aibă `version` egal cu poziția ei, iar v1 și v2 sunt fixate prin SHA. Orice intrare neconsumată cere un control pozitiv, oriunde ar fi în listă. O intrare nouă pusă pe poziția 1 e refuzată.
- **Controlul pozitiv:**
  - verdictul se recalculează din numere, nu se mai citește din flag;
  - modelul plantat trebuie să fie competent: COCO ≥ 0,50 și FP pe drum curat ≤ 0,50/cadru; un model mort sau unul care detectează peste tot sunt refuzate;
  - JSON-ul e legat prin SHA de checkpoint-ul plantat, iar spec-ul scurtăturii trebuie să fi fost comis înaintea antrenării;
  - sursa, pragurile, seed-urile și seturile trebuie să fie aceleași ca la gate-ul evaluat, cu Forge online și worker curat.
- **`--allow-dirty`** e refuzat pe RA-60 și LaF, cu excepția self-test-ului. `v2_traincal_regime` acceptă pe aceste split-uri doar baseline-uri înghețate.
- **Bug găsit și reparat:** verificarea „spec comis înaintea antrenării” ar fi refuzat orice model plantat real, pentru că rădăcina git e `Artur1/`. Self-test-ul nu l-a prins, fiindcă înlocuia verificarea git cu un stub. Am adăugat un test pe commit-uri reale din istoric.

**Corecțiile ca plan, în addendum-ul `AMD-V2-S2-H1-01-ADD1` din DECISIONS (3, 4, 6, 7).** Toate așteaptă ratificarea lui Gemini și GPT-6.3-Astra.
- **Precizie unică UEM fp32** pentru toate split-urile: FIT, VAL, CAL, RA-60 și LaF. Costul e 39,7 s/cadru, de 2,1 ori mai mult decât tf32. Toleranța de paritate pentru FlowCLAS `score_raw` e fixată înainte de măsurare.
- **Costul complet, cu controale:** 6 joburi, ~12,1 h GPU și 13,13 GiB, adică 38,36 din plafonul de 40 GiB.
  - Ca să încapă, am redus FIT de la 450 la 300 de cadre.
  - Controlul N1 pe TRAIN-VAL intră în cache. Cadrele curate sunt aceleași cadre N1, în afara peticelor.
  - Modelul plantat `h1_input_ring2px_v1` primește indiciul direct în intrări, deci nu costă nimic în plus.
- **Scurgerea de date e declarată:** FIT, VAL și CAL vin din datele pe care s-au antrenat experții. DEV-synth rămâne doar descriptiv.
- **Plafonul RA-60:** doar unul dintre E12 și E24 poate primi v3. Selecția: cel mult 6 candidați, filtrul §4 față de E05 pe TRAIN-VAL, apoi cel mai mare Δ`f1_mean`. §2.5 și §3.9 sunt amendate explicit.

**Pasul permis de audit e făcut:** builder-ul CPU `scripts/v2_h1_static_paste_build.py` (12/12) a construit seturile statice.
- `TRAIN-FIT-H1`: 300 de cadre stratificate pe 14 orașe, `set_sha256 760e3792…`.
- `TRAIN-VAL`: 296 de cadre, `set_sha256 23293704…`. Valoarea reproduce exact SHA-ul setului de validare fixat al pilot1/pilot2.
- Ambele sunt propuse pentru `DEC-011`.

**BOARD:** `V2-25` e înapoi la `review`, `V2-26` citează `715ffa8` și am adăugat rândul `V2-27`.

**Rămân deschise:**
1. Auditul cross-model GPT-6.3-Astra, după 01:41Z (corecția 9).
2. Ratificarea ADD1 și copierea în PREREG de către Gemini.
3. Verificarea parității FlowCLAS.
4. Builder-ul pentru N1 pe TRAIN-VAL.
5. După freeze, cele 6 joburi de cache prin coadă, apoi antrenarea H1.

Handoff: `coord/HANDOFF/2026-12-25-claude-iter079.md`.
