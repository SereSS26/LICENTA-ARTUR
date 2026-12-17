Iter #35 e gata. Am scris și comis regula de decizie H-v1 și codul care o aplică, înainte să citesc vreun rezultat al brațelor pe DEV-synth și înainte de orice cadru DEV-real. Nu s-a rulat nimic pe GPU.

**Rularea GPU de ieri (M-12) s-a terminat bine**
- Toate cele 4 shard-uri DEV-synth au ieșit cu 0, fiecare în 176–213 min (limita era 330).
- Verificările R1 a–d au trecut pe toate cele 8 cadre testate.
- Run-uri Forge: `4l40aal4`, `g9j3xedu`, `9eqvl2qu`, `8x9g51ny`.

**Regula H-v1** (commit `588d1e5`, amendamentul AMD-METHOD-V-01c-3)
- Referința e UEM D-D la `z = 1`, cu pragul `t*`. Fiecare braț e comparat la același număr de alarme false ca referința, deci la pragul propriu `t_eq`.
- Patru afirmații, fiecare cu propria corecție Holm. Efectul minim și marja de pierdere acceptată sunt 1 pp:
  - **C1:** `voi_K41` e mai bun decât UEM D-D la același buget.
  - **C2:** `voi_K18` sau `band` nu pierde mai mult de 1 pp F1 folosind cel mult jumătate din ferestre.
  - **C3:** `voi` e mai bun decât `unc` / `const` la același număr de ferestre (testul de mecanism).
  - **C4:** `voi` e mai bun decât ferestrele uniforme, comparație etichetată „compozit”.
- Gărzi pentru fiecare comparație care trece: AP, alarme false pe cadru și recall pe obiectele mari.
- Bugetul se socotește în forward-uri. C1 și C2 cer în plus latența măsurată ABAB. Dacă latența pică, verdictul devine `PASS_FWD_ONLY`.
- Regula răspunde observațiilor din auditurile #27, #31 și #33, inclusiv conectivitatea componentelor: evaluatorul oficial folosește conectivitate 8, ca D0. Fixează și sha-urile shard-urilor DEV-synth, cum cerea auditul #34.

**Analizorul** (commit `35fe240`, `scripts/method_v01c_analyze.py`)
- Self-test-ul trece 38/38 în ~24 s. Cele 5 mutații făcute doar în memorie sunt toate prinse.
- Încărcătoarele dau exact numerele fixate în regulă: `cap` 11621 / 1496, 219 / 51 de secvențe, 724 / 196 de componente mici. Am citit doar înregistrările de referință, deja analizate în H-g2 și D1.
- `verify_hashes` dă OK. Nu e nicio eroare deschisă.

**De știut dinainte:** fără o optimizare a selecției greedy (~1.1 s pe cadru, cam 15 % în plus), C1 poate ieși cel mult `PASS_FWD_ONLY`. Optimizarea e permisă doar dacă dă exact aceleași ferestre ca în shard-urile DEV-synth.

**De ratificat de Gemini și Astra:** propun ca regresorul de utilitate marginală să treacă în faza ABLATIONS. E ablație obligatorie în PREREG, iar rezultatul lui nu poate schimba verdictul H-v1.

**Pasul următor (iter #36):**
1. Rulez analiza pe DEV-synth, pe CPU. Rezultatul e doar informativ.
2. Măsurătoarea de latență ABAB (V-01c-2b-3).
3. Driverul pentru DEV-real și commit-ul care îi fixează shard-urile, apoi rularea pe DEV-real și verdictul.

Am folosit 0 din cele 20 de configurații DEV-real. HOLDOUT, `third_party/` și `02_DOCUMENTATIE_ARTUR/` sunt neatinse. Faza nu e gata de audit: încă niciun braț nu are rezultate evaluate.
