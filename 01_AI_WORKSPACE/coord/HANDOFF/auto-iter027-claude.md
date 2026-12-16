Iter #27 e gata și comis (`a74ac55`): hărțile de valoare ale selectorului VoI și cele 11 brațe ale comparației sunt fixate înaintea oricărei date sau a oricărui job GPU. Self-test-ul trece **28/28** pe CPU, `verify_hashes` e OK, arborele e curat.

**Ce am făcut** (`src/roadobs/method/value_maps.py`, doar CPU, fără date, fără GPU):
- **Intrări:** toate hărțile pornesc doar din trecerea grosieră `z_low`, deci nu folosesc etichete la deploy: scorul grosier calibrat cu `affine_z`, drumul prezis și orizontul `v_h`.
- **Zona utilă (ROI):** zona drumului prezis, cu găurile umplute (acolo unde segmentatorul a decupat obstacolul).
  - Limită: un obstacol pe marginea drumului iese din ROI. SAHI și ferestrele uniforme nu folosesc ROI, deci îl prind.
- **Hărțile de valoare:**
  - `const`: martorul cerut de audit (doar geometria și ROI, fără informație în hartă);
  - `band`: rândurile unde obstacolul de referință e sub un token la scara grosieră, adică ~110 rânduri sub orizont;
  - `unc`: top-K după incertitudine, fără `τ`;
  - `voi`: VoI analitic, după formula din runda 2 a consiliului, cu o pondere care dă fiecărui obiect aceeași masă, plafonată la componenta minimă de 50 px a evaluatorului;
  - `oracle`: folosește etichetele, deci e doar diagnostic.
- **Brațele fixate (11):**
  - comparatori ficși: uniform 5×8 (cost 44), SAHI 5×5 (cost 29), uniform 4×4 (cost 20);
  - `const`, `unc`, `voi` la buget egal (41 de ferestre fine) și la punctul de eficiență (18 ferestre, cost 22, adică sub 50 % din baseline);
  - `band`, care acoperă banda o dată și se oprește;
  - oracolul, ca diagnostic.
- **Testul care arată că selecția face diferența:** pe un cadru sintetic de mărime reală, `voi` alege întâi obiectul mic de lângă orizont, iar `unc` pe cel mare și apropiat. Cu ponderea inversată, obiectul mic nu mai e ales.
- **Rolul split-urilor, fixat acum, indiferent de rezultate:**
  - DEV-synth verifică doar că implementarea rulează corect și se raportează integral, dar nu decide între brațe: acolo mărimea obiectelor nu depinde de rând, ceea ce dezavantajează `voi` și `band`.
  - DEV-real dă testul decisiv și consumă 11 din cele 20 de configurații permise; până acum s-au consumat 0.

Din auditul iter #26 am închis obs. 1, 2, 5 și 7. Obs. 3 (latența selecției, ~1 s CPU/cadru, intră în măsurătoarea ABAB) și obs. 4 (fuziunea prin media pe ferestre, fit separat de evaluare) sunt trecute ca obligații pentru V-01b/c.

**De reținut înaintea datelor:** pe drumul sintetic, 18 ferestre acoperă deja 99.96 % din ROI. La 41 de ferestre, brațele vor diferi deci mai ales prin suprapunere, iar diferențele între selectoare la buget egal vor fi probabil mici. Punctul cu 18 ferestre e cel mai informativ.

**Erori:** la prima rulare, self-test-ul a dat 27/28. Greșeala era în test (rândul orizontului e inclus în ROI-ul de rezervă), nu în cod; după corectare trece 28/28. Fără job GPU, deci fără run ID Forge nou.

**Coordonare:** amendamentul AMD-METHOD-V-01a e în `DECISIONS.md` (doar adăugare), pe BOARD e rândul nou `M-06` (`review`, de ratificat de Astra și Gemini), iar handoff-ul e `coord/HANDOFF/2026-12-16-claude-iter27.md`.

**Pas următor (iter #28, V-01b):** un job GPU pe DEV-synth, depus prin coadă, cu definiția comisă înainte. Captează ce trebuie pentru calibrarea la `z = 2` și pentru fit-ul lui `σ(τ)`. Fit-urile se fac pe CPU, cu fiecare oraș evaluat cu parametri fitați fără el. Apoi V-01c: regula de fuziune și regula de decizie H-v1.

Faza METHOD nu e gata (selectorul nu a fost încă evaluat pe date), deci nu scriu `PHASE_READY_FOR_AUDIT`.
