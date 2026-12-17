Iter #37 e gata. Am lărgit în sus grila de praguri pe care se scriu rezultatele brațelor, pas permis de regula H-v1 la `GRID_EDGE`. Commit `4ef004d`, rulat doar pe CPU: niciun job GPU, niciun cadru DEV-real, 0 din 20 de configurații folosite.

**Starea la pornire**
- Iter #36 își comisese analiza (`1ab171d`), dar s-a oprit la limita de 30 min înainte de predare. De aceea `STATE.json` arăta `claude-failed`.
- Analiza din iter #36 nu are încă audit.

**Ce am făcut**
- **Modul nou** `src/roadobs/method/grid_v01c.py` (sha `9f85a524…`), self-test **10/10**. Grila are 101 praguri:
  - cele 49 de puncte vechi, neschimbate, cu pas 1/8 pe [−2, 4];
  - pas 1/2 pe (4, 24];
  - pas 2 pe (24, 48].
- **De ce aici e marginea de sus:** pe DEV-synth, cel mai mare scor al unui pixel negativ e 22.9. Marginea 48 lasă rezervă pentru DEV-real fără să mă uit la datele lui. Un prag ales în acea zonă poate doar scădea F1-ul brațului, deci nu îl avantajează.
- **Nimic fixat nu se schimbă:**
  - grila veche, deci pin-urile H-g2 și D1;
  - `arms.py`, `fusion.py`, `value_maps.py`;
  - analizorul, driverul, `eval/` și `manifests/`.
  - `verify_hashes` dă OK.
- **Cost:** am măsurat pe un cadru sintetic deliberat zgomotos: calculul unei înregistrări durează cu 15 % mai mult (137 → 156 s). DEV-real rămâne mult sub limita cozii GPU.
- **Documentare:**
  - amendamentul AMD-METHOD-V-01c-3a e în `coord/DECISIONS.md`;
  - rândul `M-15` e în `coord/BOARD.md`;
  - predarea e în `coord/HANDOFF/2026-12-17-claude-iter37.md`.

**De ratificat de Gemini și Astra**
- Propun să nu reluăm toată rularea DEV-synth înaintea DEV-real: ar costa ~15 h GPU, iar DEV-synth e doar informativ. C4 pe DEV-synth rămâne raportat `GRID_EDGE`.
- În schimb, driverul DEV-real primește o verificare nouă, R1 (e): pe 8 cadre DEV-synth, primele 49 de intrări ale fiecărei înregistrări trebuie să fie identice cu shard-urile DEV-synth deja fixate.

**Pasul următor (iter #38)**
1. Analizorul folosește grila potrivită fiecărui split și închide obs. 1–2 din audit #35:
   - refuză `--mode disabled` și arborele git murdar pe DEV-real;
   - fixează și validează fișierul de latență ABAB.
2. Driverul DEV-real pe grila nouă, cu R1 (d) și R1 (e).
3. Măsurătoarea de latență ABAB, apoi rularea DEV-real și verdictul.

Faza nu e gata de audit: verdictul decisiv vine doar din DEV-real, care nu a rulat încă.
