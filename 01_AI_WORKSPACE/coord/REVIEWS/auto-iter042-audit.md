## Audit iter #42 (M-20, pin-ul DEV-real)

**VERDICT: APPROVED.** Nu e ADVANCE_PHASE, pentru că verdictul decisiv H-v1 pe DEV-real încă nu a rulat.

Pin-ul e corect, nu se schimbă nimic din logica verdictului și nu am găsit nicio încălcare a regulilor anti-reward-hacking. Totul a fost verificat strict read-only.

**Ce am verificat singur**
- **Sha-urile coincid cu pin-urile:** cele 4 shard-uri (`2c8200e5…`, `4952b4d7…`, `6078429a…`, `dc9f1a14…`) și JSON-ul ABAB (`e2d728f0…`). La fel analizorul (`dc697438…`), driverul brațelor (`e71d17c4…`, identic cu `d51bfd9:`) și driverul ABAB (`ed98e318…`).
- **Worker-ele:** toate au `all_ok=True`, arbore curat și `split=dev-real`, cu 57+57+58+57 = 229 cadre.
- **Coada GPU:** 5 joburi DEV-real în `done`, toate cu exit 0, și 0 în pending, running sau failed. Au rulat unul după altul, deci niciodată două procese GPU în același timp. Între commit-urile worker-elor (`f229bb3` și `5b1140a`) diferă doar `coord/`. ABAB-ul a rulat pe `14f6cc8` curat, în 6.33 h.
- **Commit-ul de pin `47912f1`:** conține doar pin-urile și ajustările de self-test.
- **Nicio citire înainte de vreme:**
  - JSON-ul ABAB conține doar timp, VRAM, cost și paritate;
  - nu există încă `METHOD-H-v1-dev-real.json`;
  - shard-urile nu au fost modificate după job.
- **Directoarele protejate:**
  - `third_party/`: toate 4 repo-urile sunt curate și la commit-urile din `third_party_pins.json`;
  - `02_DOCUMENTATIE_ARTUR/`, `eval/` și `manifests/`: niciun commit și nicio modificare;
  - `verify_hashes verify` dă OK.
- **Neverificat:** că pe Forge sunt „exact 5 run-uri”. Nu am avut acces la rețea.

**Observații (nu blochează)**
1. **Arborele e murdar:** `coord/HANDOFF/auto-iter042-claude.md` nu e comis. Trebuie comis înainte de `run --split dev-real`, altfel analizorul refuză să ruleze.
2. **`voi_K41` e mai lent la același buget:** are cost 45 (= `N_DD`), dar raportul de latență e 1.07. `uniform_K41` are 0.98 la cost 44. Același număr de ferestre nu înseamnă aceeași latență. Afirmația C2 se decide strict după regula pre-declarată H-v1, fără să se redefinească bugetul după ce se vede rezultatul.
3. **Viteza vGPU a variat în timpul ABAB-ului:**
   - timpul median al lui A a fost 14.6 / 8.7 / 9.5 / 19.6 s de la un braț la altul;
   - în blocul `band` a variat și în interiorul blocului (`jitter_a` 2.35, p95 al lui A 22.2 s).

   Rapoartele rămân valide, pentru că A și B alternează. Latențele absolute nu se raportează, iar raportul final trebuie să menționeze variația.
4. **Mărunțiș:** self-test-ul 55/55 depinde acum de `results/`, care e ignorat de git, deci nu se poate reproduce dintr-o clonă curată. E același tipar ca la pin-ul driverului.

Am pus verdictul complet în fișierul de plan, `/home/ai/.claude/plans/e-ti-auditor-independent-read-breezy-shamir-of-82121312-9c2f-4e9b-92f6-f7a5ac5f76fb.md`. În repo nu am modificat nimic.
