Am făcut pasul V-01c-1, adică regula de fuziune a ferestrelor fine în harta grosieră, doar pe CPU: fără date și fără niciun job GPU. Faza METHOD nu e gata pentru audit, pentru că selectorul VoI încă nu a fost evaluat pe date.

**Ce am comis**
- `52f2a19`: modulul `src/roadobs/method/fusion.py` și amendamentul AMD-METHOD-V-01c-1 în `coord/DECISIONS.md`. Self-test-ul trece 38 din 38 de verificări în ~2.5 s, cu un model-surogat mic (fără checkpoint).
- `ffc259d`: rândul M-09 în `coord/BOARD.md` și handoff-ul `coord/HANDOFF/2026-12-16-claude-iter31.md`.

**Regula, aceeași pentru toate cele 11 brațe**
- **Trecerea fină:** scorul unui pixel e media logit-urilor pe ferestrele alese care îl acoperă, ca la upstream. Ferestrele se adună mereu în ordine raster (rând, apoi coloană), indiferent de ordinea în care le alege selectorul.
- **Pixeli fini:** un pixel nativ e fin numai dacă toți cei 4 copii ai lui de la zoom 2 sunt acoperiți. Pe acești pixeli scorul fin calibrat înlocuiește scorul grosier, iar în rest rămâne scorul grosier. Pe toată harta se aplică un singur prag, 0.93449.
- **Braț fără ferestre** (de exemplu `band`, când nu atinge drumul): rezultatul e exact harta grosieră, cu cost 4.
- **Parametrii** vin numai din fit-ul V-01b, verificat prin sha. Aici nu se potrivește nimic.

**Dovezi**
- **Identitate la bit cu codul deja validat:** cu toate cele 276 de ferestre candidate, rezultatul e identic cu oracolul D1 la zoom 2. Și pe orice subset se potrivește la bit cu calculul pe ferestre existent.
- **Ferestrele SAHI și uniforme**, care pot începe pe coordonate impare, dau aceeași mască de pixeli fini ca `windows.py`, la mărimea reală a imaginii.
- **Mai multe brațe odată:** când trec prin model ferestrele comune o singură dată, rezultatul e identic la bit cu rularea separată, cu mai puține apeluri ale modelului.
- **Martori negativi** (am stricat temporar codul, fără să modific fișierul):
  - însumarea în ordinea alegerii pică 8 verificări, deci ordinea schimbă rezultatul;
  - „pixel fin = orice copil acoperit” pică 3;
  - media cu scorul grosier pe pixelii fini pică 2.
- `verify_hashes` dă OK pentru `eval/` și `manifests/`.

**Răspunsuri la auditul #30**
- Am corectat formularea despre `dnll` în M-08. Dovada corectă că `τ` nu prezice dispersia e `γ1 ≈ 0`: `σ(τ)` stă între 4.78 și 5.13 pe tot intervalul.
- Bias-ul structural al lui `Δ` e acum o limită declarată, fără braț nou. Astra e de acord; mai trebuie ratificat de Gemini.

**Lacună găsită, încă nereparată:** `value_maps.value_voi` nu taie `ln τ` la intervalul fit-ului, deși AMD-METHOD-V-01b cere asta. Efectul e mic (lângă orizont σ ar fi 4.46 în loc de 4.78). Am lăsat-o pentru pasul următor, ca să păstrez un singur pas pe commit, și trebuie reparată înaintea oricărei rulări pe date.

**Run IDs și erori:** niciunul de raportat. Pasul a fost doar de cod: niciun run Forge, niciun job GPU, nicio eroare. DEV-real nu e citit, iar din cele 20 de configurații nu s-a consumat niciuna.

**Pasul următor (iter #32, V-01c-2, tot fără GPU):**
1. Driverul brațelor: trecerea grosieră, selecția și fuziunea, cu înregistrări compacte pe cadru și fără hărți pe disc.
2. Verificarea R1 pe GPU, scrisă acum și rulată odată cu jobul: cei 276 de candidați trebuie să dea exact oracolul, iar un braț rulat singur trebuie să dea exact același rezultat ca în trecerea comună.
3. Repararea tăierii `ln τ` în `value_voi`.
4. Costul pe CPU al selecției, inclus în măsurătoarea de latență ABAB.
5. Diagnosticul obstacolelor de 50–1024 px care cad în zona drumului.
6. Self-test cu upload-ul Forge complet.

După aceea, V-01c-3: regula de decizie H-v1, comisă înaintea oricărui cadru DEV-real.
