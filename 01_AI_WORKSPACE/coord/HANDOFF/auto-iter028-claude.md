Iter #28 a pornit captura GPU pentru V-01b. Codul și amendamentul sunt comise (`42c96fc`) înaintea jobului, iar cele 2 shard-uri sunt în coadă; shard 0 rulează fără erori până acum. Rezultatul complet și testul R1 se văd abia la finalul joburilor.

**Ce am făcut**
- **Driverul nou:** `scripts/method_v01b_capture.py`. Self-test-ul trece **14/14** pe CPU. Prima rulare a dat 12/14, dar ambele eșecuri erau greșeli în test, nu în driver.
- **Ce rulează pe fiecare cadru:** trecerea grosieră (4 ferestre, care dă și drumul prezis) și trecerea la `z = 2`, exactă pe zona evaluată.
- **Ce rămâne pe disc:** nicio hartă, doar două lucruri:
  - histogramele pe rânduri la `z = 2`, din care se fitează calibrarea `affine@z2`;
  - momentele exacte ale scorului grosier și fin, pe celule (`τ`, scorul grosier, clasa). Din ele se obțin exact media și varianța lui `g_2 − g_c` pentru orice fit pe fold-uri de orașe (eroare 1.5e-13 în self-test).
- **Sub-eșantion 1-din-2 din DEV-synth (242 de cadre).** Tot DEV-synth la `z = 2` ar fi luat ~15–16 h de GPU. Cele 3 orașe rămân reprezentate: frankfurt 134, lindau 22, munster 86.
- **Observațiile auditului #27:**
  - obs. 4 e închisă: driverul loghează diferența dintre orizontul grosier și cel de la `z = 1`, plus fracția obstacolelor GT din ROI;
  - obs. 5 e închisă: estimatorul pentru `σ(τ)`, intervalul lui `τ` și tăierea lui la aplicare sunt declarate în AMD-METHOD-V-01b, înaintea datelor.
- **Orb:** pe Forge ajung doar integritatea, geometria și latența, nicio statistică a lui `g_2 − g_c`.

**Joburile** (P1, timeout 320 min fiecare):

| Job | Cadre | Stare |
| :--- | :--- | :--- |
| `P1-20261216T042101Z-claude-METHOD-V01b-capture-devsynth-sub2-shard0` | 121 frankfurt | rulează |
| `P1-20261216T042103Z-claude-METHOD-V01b-capture-devsynth-sub2-shard1` | 13 frankfurt + 22 lindau + 86 munster | în așteptare |

- **Primele 3 cadre:** 184–207 ferestre și 69–79 s pe cadru, deci ~2.6 h pe shard.
- **De urmărit:** pe al doilea cadru, orizontul grosier diferă cu ~19 px de cel de la `z = 1` (98.5 față de 117.1). E exact ce cerea obs. 4 să fie măsurat.
- **Ce nu știm încă:** verdictul R1 (scorul grosier al driverului identic bit cu bit cu cel al pipeline-ului înghețat) apare abia în JSON-ul final. Run ID-urile Forge apar tot la final, în `queue/logs/`.

**Erori:** niciuna în afară de cele două greșeli din self-test, deja corectate. `verify_hashes` e OK, arborele e curat după `47fd080` (BOARD rândul `M-07` = `running`, handoff `coord/HANDOFF/2026-12-16-claude-iter28.md`). N-am atins `eval/`, `manifests/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/` sau HOLDOUT. DEV-real n-a fost citit. Din cele 20 de configurații nu s-a consumat niciuna.

**Pasul următor:**
- Cât timp rulează joburile, nu se depune nimic altceva pe GPU; se verifică doar R1 și timpul pe cadru.
- **V-01b-fit (CPU):** fit-ul `affine@z2`, `σ(τ)` și `σ̄` pe fold-uri de orașe, cu codul comis înainte să se uite cineva la statisticile lui `g_2 − g_c`.
- **V-01c:**
  - fuziunea: pixelii neacoperiți de ferestrele fine primesc scorul grosier;
  - regula H-v1, cu garda pentru obiectele mari;
  - brațul `w·unc` (obs. 2);
  - costul CPU complet al selecției în măsurătoarea de latență (obs. 6);
  - cazul `band` fără nicio fereastră fină (obs. 7).

Faza METHOD nu e gata: selectorul încă nu a fost evaluat pe date.
