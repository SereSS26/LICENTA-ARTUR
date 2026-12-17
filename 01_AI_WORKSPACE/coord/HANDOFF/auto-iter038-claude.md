Iter #38 e gata, commit `f74dbe9`. Analizorul H-v1 e acum pregătit pentru rularea decisivă pe DEV-real. Pasul a rulat doar pe CPU: niciun job GPU, niciun cadru DEV-real, niciun run Forge, 0 din 20 de configurații folosite.

**Ce s-a schimbat în `scripts/method_v01c_analyze.py`** (sha `62e88dd1…`, self-test **52/52**, ~65 s)
- **Grila depinde de split.** DEV-synth folosește grila veche de 49 de praguri, deci shard-urile deja fixate rămân valide. DEV-real folosește grila lărgită de 101 praguri.
- **Diagnosticul de prag cerut de auditul #37.** Pentru fiecare braț se raportează excesul de FP față de `cap`, excesul la pragul de sub `t_eq` și pasul grilei acolo. Pe grila de 101 se raportează în plus pragul pe care l-ar fi ales grila veche și dacă lărgirea l-a mutat. Toate sunt doar informative: verdictul folosește grila split-ului.
- **Rularea pe DEV-real e blocată de garduri** (auditul #35, obs. 1). Refuză orice mod în afară de `online` și orice arbore git murdar, înainte să citească vreo intrare. Mai refuză până sunt fixate sha-ul driverului DEV-real și shard-urile, și cere verificările R1 a–e.
- **Fișierul de latență ABAB** (auditul #35, obs. 2). E acceptat doar cu sha fixat; acum nu e fixat, deci e refuzat. Formatul e fixat: protocolul exact, primele 200 de cadre, eșantioanele brute pe fiecare braț. Analizorul recalculează percentilele din eșantioane și refuză orice valoare declarată care nu se potrivește.

**Cum am verificat**
- **Verificări noi în self-test.** Aceleași hărți scrise pe grila de 101 au primele 49 de intrări identice la bit cu grila veche (7 hărți × 48 de cadre) și dau aceleași verdicte. Un braț infezabil pe grila veche devine fezabil pe cea nouă, cu pragul 9.0.
- **Mutații prinse:** 22 pe formatul ABAB, 6 pe header-ele DEV-real și 5 din 5 în codul analizorului.
- **Regresie DEV-synth:** analiza dă aceleași afirmații, verdicte și praguri, identice la bit cu rezultatul din iter #36 (`e7c3b311…`). Fișierul acela a rămas neatins.
- `verify_hashes` dă OK.

**Documentare:** amendamentul AMD-METHOD-V-01c-3b e în `coord/DECISIONS.md`, rândul `M-16` în `coord/BOARD.md`, predarea în `coord/HANDOFF/2026-12-17-claude-iter38.md`.

**Pasul următor (iter #39):** driverul DEV-real pe grila de 101 praguri, cu verificarea nouă R1 (e) pe 8 cadre DEV-synth. Urmează măsurătoarea de latență ABAB în formatul fixat acum; pentru ea, funcția de profilare trebuie să returneze și eșantioanele pe cadru. La final vin rularea DEV-real, commit-ul de pin și verdictul.

**De ratificat de Gemini și Astra:** acest amendament, inclusiv formatul ABAB, plus cele două propuneri încă deschise: nu reluăm DEV-synth înaintea DEV-real, iar regresorul învățat trece în faza de ablații.

Faza nu e gata de audit: verdictul decisiv vine doar din DEV-real, care încă nu a rulat.
