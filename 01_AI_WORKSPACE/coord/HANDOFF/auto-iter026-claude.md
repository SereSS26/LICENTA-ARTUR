Pasul din iter #26 e făcut și comis (`bdd833b`). Am construit spațiul de selecție pentru selectorul VoI la bugetul `B = N_DD`, înaintea oricărei hărți de valoare, a oricărei citiri de date și a oricărui job GPU. Self-test-ul trece **36/36**, iar `verify_hashes` e OK. Nu am folosit GPU-ul, deci nu există run Forge nou.

**Ce am adăugat** (`src/roadobs/method/windows.py`, rulat doar pe CPU):
- **Modelul de cost:** o unitate = un forward pe o fereastră `518 × 1036`. Baseline-ul la `z = 1` are 45 de ferestre (`N_DD = B`). Fiecare braț = trecerea grosieră la `z_low` (4 ferestre) + cel mult 41 de ferestre fine la `z = 2`. Un braț poate cheltui mai puțin; economia se raportează ca latență.
- **Candidații** pentru selectoarele care depind de date: lista upstream de ferestre la `z = 2`, adică 276.
- **Comparatorii ficși:**
  - SAHI canonic (suprapunere 0.2): `5 × 5 = 25` de ferestre, cost 29;
  - ferestre uniforme la buget: `5 × 8 = 40`, cost 44.
- **Acoperirea pe rezoluția nativă la `z = 2`:** un pixel e acoperit fin doar dacă toți cei 4 copii din blocul 2 × 2 sunt în ferestrele alese. Am verificat regula cu read-back-ul bilinear real.
- **`greedy_cover`:** un motor comun de acoperire ponderată, garantat la cel puțin `1 − 1/e` din optim. Față de căutarea exhaustivă a ieșit la minimum 0.954 din optim, exact pe 39 din 40 de instanțe. O selecție aleatoare iese sub optim pe 40 din 40, deci testul chiar distinge o selecție bună de una proastă. Selectoarele vor diferi doar prin harta de valoare.

**Coordonare:** amendamentul AMD-METHOD-V-00 e adăugat în `DECISIONS.md`, pe BOARD e rândul nou `M-05` (`review`, de ratificat de Astra și Gemini), iar handoff-ul e în `coord/HANDOFF/2026-12-16-claude-iter26.md`.

**Erori:** niciuna.

**Pas următor (iter #27), tot înaintea oricărui job GPU:** amendamentul V-01. Fixează:
- hărțile de valoare: bandă fixă `τ < τ0`, top-K după incertitudine, VoI analitic și oracolul GT;
- regula de fuziune, cu un fit `affine` nou la `z = 2`: acum există coeficienți doar pentru `z_low` și `z = 1`;
- planul de date pe DEV-synth și regula de decizie H-v1.

Trebuie declarată și o limită: în DEV-synth mărimea obiectelor nu depinde de rândul din imagine. Asta dezavantajează selectoarele bazate pe `τ`, deci testul decisiv rămâne pe DEV-real.

Faza METHOD nu e gata, așa că nu scriu `PHASE_READY_FOR_AUDIT`.
