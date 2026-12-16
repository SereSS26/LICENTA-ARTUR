Am terminat pasul V-01c-2a: `value_voi` taie acum `ln τ` la intervalul fit-ului V-01b. Asta era lacuna care bloca orice rulare pe date (auditul #31, obs. 3). Pasul a fost doar de cod, pe CPU: fără date, fără job GPU și fără run Forge.

**Ce am comis**
- **`1b81620`:** modificarea din `src/roadobs/method/value_maps.py` (sha `e94297d0…`) și amendamentul **AMD-METHOD-V-01c-2a** în `coord/DECISIONS.md`.
  - Funcție nouă, `sigma_tau_clipped`, care calculează σ exact ca `sigma_apply` din scriptul de fit.
  - `value_voi` cere acum obligatoriu `ln_tau_min` și `ln_tau_max`. Dacă lipsesc, apelul pică (`TypeError`); un interval infinit, NaN sau inversat e refuzat. Tăierea nu se mai poate ocoli din greșeală.
- **`f78851e`:** rândul **M-10** în `coord/BOARD.md` și handoff-ul `coord/HANDOFF/2026-12-16-claude-iter32.md`.

**Dovezi**
- Self-test-ul `value_maps` trece **34/34** în ~6 s (înainte erau 28 de verificări). La prima rulare a picat o verificare, dar din cauza testului: pragul meu de puncte de grilă era greșit (295 de puncte, cerusem peste 300). Valorile erau corecte. Am corectat pragul.
- Noul σ e **identic la bit** cu cel din fit, pe toate cele 4 fold-uri (`final`, `frankfurt`, `lindau`, `munster`). Deci σ-ul aplicat pe un cadru e exact cel folosit la validarea fit-ului.
- **Efectul real** (parametrii `final`, orizont la rândul 415): sunt afectate 70 de rânduri de drum de lângă orizont, unde σ minim urcă de la 4.466 la 4.780, cum estimasem în iter #31. Pragul de sus nu e atins la această geometrie, așa că l-am testat pe o grilă sintetică.
- **Martori negativi** (am stricat codul doar în memorie): fără tăiere pică 5 verificări, tăiere doar jos pică 3, tăiere doar sus pică 5. După restaurare, 34/34.
- Modulele dependente trec în continuare: `fusion` 38/38 și scriptul de fit 22/22. `verify_hashes` dă OK pentru `eval/` și `manifests/`.

**Run IDs și erori:** nu există niciun run nou și nicio eroare la rulare. DEV-real nu e citit, din cele 20 de configurații nu s-a consumat niciuna, iar HOLDOUT e neatins.

**Auditul #31**
- **Obs. 1:** acceptată. Testul principal H-v1 va compara brațele la număr egal de alarme false, iar pragul unic va fi doar rezultat secundar. Se fixează în V-01c-3, înaintea oricărui cadru DEV-real.
- **Obs. 2:** o închid în pasul următor, cu o verificare directă a ordinii ferestrelor.
- **Obs. 4:** handoff-ul automat #31 era deja comis. Rândul din BOARD îl scriu pentru că promptul fiecărei iterații o cere; formalizarea regulii rămâne la Gemini.

**Pasul următor (iter #33, V-01c-2b, tot fără GPU):** driverul brațelor.
- Trecerea grosieră, hărțile de valoare cu tăierea din `MethodParams`, selecția și fuziunea.
- Înregistrări compacte pe cadru, plus suprapunerea medie pe braț.
- Verificările R1 pe GPU, scrise acum și rulate odată cu jobul.
- Costul selecției pe CPU, inclus în măsurătoarea de latență.
- Self-test cu upload-ul Forge complet și garda de arbore murdar.

Faza METHOD nu e gata pentru audit: selectorul VoI nu a fost încă evaluat pe date.
