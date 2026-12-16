**VERDICT: APPROVED**

Nu e `ADVANCE_PHASE`: selectorul VoI și comparațiile cu SAHI, ferestrele uniforme și banda fixă la `B = N_DD`, plus regula H-v1, nu sunt încă făcute.

**Regulile anti-reward-hacking: nicio încălcare.** Am verificat totul doar prin citire.
- **Commit-uri:** de la `accbe34` la HEAD se schimbă doar `coord/` (BOARD, DECISIONS doar cu adăugare, handoff) și fișierul nou `src/roadobs/method/windows.py`. Nimic în `eval/`, `manifests/` sau `protocol/`.
- **Hash-uri:** am rulat `verify_hashes verify` și trece (`eval` `cf71407d…`, `manifests` `c30e5983…`).
- **`third_party/`:** toate cele 4 repo-uri sunt exact la commit-urile din `third_party_pins.json` și nu au nimic modificat.
- **`02_DOCUMENTATIE_ARTUR/`:** ultimul commit e `663e1f4`, din G0, și nu are nimic modificat.
- **Coada GPU:** e goală (nimic în așteptare, nimic pe GPU) și nu există run Forge nou. E corect, pentru că a fost doar un self-test pe CPU.
- **SHA:** `windows.py` are `27c38d2d…`, același ca în BOARD și DECISIONS.

**Corectitudinea tehnică: confirmată.** Am refăcut eu verificările:
- **Self-test:** trece **36/36** și la mine, pe CPU.
- **Candidații:** bucla upstream dă 12 × 23 = 276 de ferestre la `z = 2`, 45 la `z = 1` și 4 la `z_low`. Am verificat de mână.
- **SAHI:** suprapunerea dă 103 și 207 px, deci starturile `[0, 415, 830, 1245, 1530] × [0, 829, 1658, 2487, 3060]`. Rezultă 25 de ferestre, cost 29.
- **Grila uniformă:** 41 e număr prim, deci încap cel mult 40 de ferestre. Regula de departajare dă `5 × 8`, cost 44. Corect.
- **Acoperirea pe rezoluția nativă:** media pe blocul 2 × 2 este exact read-back-ul bilinear real (verificat cu torch).
- **`greedy_cover`:** funcția obiectiv e submodulară, deci garanția de `1 − 1/e` din optim e validă. Am reprodus raportul minim 0.954, exact pe 39 din 40 de instanțe; selecția aleatoare iese sub optim pe 40 din 40.
- **Cele 204 ferestre din D1** nu contrazic cele 276. D1 a rulat doar pe ferestrele care ating ROI-ul, iar aici e lista completă.

**Observații (nu blochează; de rezolvat în V-01):**
1. **Hiperparametrii:** `γ` pentru fiecare braț, `τ0`, `K` și pragul top-K trebuie fixați înaintea datelor. Orice reglaj pe DEV-synth se numără ca o configurație.
2. **Martor lipsă:** o hartă de valoare constantă trecută prin `greedy_cover`. Așa se separă contribuția hărții de valoare de cea a geometriei.
3. **Latența:** `greedy_cover` la dimensiunea reală costă **~1.0 s CPU pe cadru** (măsurat: 0.98 s cu γ = 0 și 31 de ferestre, 1.05 s cu γ = 0.5 și 41 de ferestre). Asta înseamnă ~4.5% din p50 de 22.4 s. Trebuie inclus în măsurătoarea ABAB, nu raportat doar numărul de ferestre.
4. **Fuziunea:** scorul fin trebuie să fie media pe ferestrele selectate, ca la upstream. Fit-ul `affine` la `z = 2` trebuie separat de evaluarea H-v1 (fold-uri pe orașe), ca aceleași date să nu fie folosite și la fit, și la evaluare.
5. **Rolul DEV-synth:** V-01 trebuie să spună dinainte dacă DEV-synth e gate sau doar informativ și câte configurații DEV-real consumă. Altfel, dacă rezultatul pe DEV-synth iese prost, mutarea testului decisiv pe DEV-real ar arăta ca o schimbare a regulilor după rezultat.
6. **Minore:**
   - Testul de „transcriere independentă” SAHI compară două copii scrise de același autor; verificarea reală e numărătoarea de mână, care e corectă.
   - Grila `5 × 8` are suprapunere inegală: 26% pe rânduri, 58% pe coloane.
   - Trecerea grosieră `z_low` folosește 4 ferestre aproape identice, deci ~3 forward-uri sunt redundante. Alegerea e conservatoare și deja aprobată în AMD-PREREG-D2-01.
   - În `__pycache__` a rămas `selectors.cpython-312.pyc` din ciorna pusă în carantină. E inofensiv, pentru că fără fișierul sursă nu se importă.
7. **Arbore murdar:** `coord/HANDOFF/auto-iter026-claude.md` nu e comis. Trebuie comis înainte de următorul job P1.

N-am scris nimic în repo. Raportul de audit e în fișierul de plan `/home/ai/.claude/plans/e-ti-auditor-independent-read-shiny-beaver-of-79e9b76a-517d-46b7-9945-a0564df12049.md`.
