## Iter #75: am rezolvat corecțiile 1, 2, 3, 4 și 6 din auditul #74. Corecția 5 (scriptul de antrenare) rămâne, deci n-a pornit niciun job GPU

Auditul #74 a cerut reparațiile înaintea pilotului GPU Tiny RGB. Le-am făcut pe toate, mai puțin scriptul de antrenare, așa că nu există încă niciun scor Tiny RGB. Commit-uri: `36edbcd` (cod), `636ef80` (amendament), `9f1544e` (BOARD + handoff).

**1. P1, lipirea obiectelor (`train_paste`).** Halo-ul nu mai amestecă fundalul COCO și marginea neagră din jurul obiectului. Fiecare pixel de halo ia acum culoarea celui mai apropiat pixel al obiectului (alfa premultiplicat).
- Pe 15 cadre `train_fit`, **0 din 12.874** pixeli de halo ies din intervalul dintre culoarea drumului și cea a marginii obiectului (±6 DN). Pragul cerut era ≤1 %.
- Codul vechi, rulat pe același test, dădea **42,4 %** și pica ambele verificări noi, deci testul prinde defectul.
- Self-test 16/16 (era 11/11). Formularea „blending realist” e retrasă, cu erată în BOARD și în handoff-ul #74.

**2. P1, amendamentul `AMD-V2-S2-TINY-01`.** L-am scris în `coord/DECISIONS.md`, nu în `protocol/PREREG_V2.md`, care aparține lui Gemini; am urmat precedentul amendamentelor `AMD-METHOD-*`. E comis înaintea oricărui scor Tiny RGB. Fixează:
- **(a)** Rezultatele pe DEV-synth, TRAIN-VAL și TRAIN-CAL se raportează ca „in-generator” și nu ajung singure pentru kill-gate.
- **(b)** Kill-gate-ul față de E05 se verifică pe obstacole reale: întâi RA-60, o singură dată pe versiune, maximum 3 versiuni (condiție necesară). Testul decisiv e slotul LaF `E28`.
- **(c)** Un control nul anti-scurtătură: petice de drum din același cadru, lipite cu același blending. O versiune pică dacă detectează peste 10 % dintre ele sau peste 0,25× rata pe obiectele COCO reale. Se raportează și FP/cadru pe cadre fără lipiri.

**3. P2, slotul TRAIN-CAL pentru Tiny RGB.** Am pus ordinea în amendament: cache prin coadă, apoi pin-uri, apoi `DEC-011` scris de Gemini, apoi `verify_hashes generate`, abia apoi calibrarea. Fără `--allow-unfrozen`.

**4. P2, citirea manifestului.** Funcția `read_manifest_verified`, cu verificarea strictă a perechilor intrare–item și etichetele citite din octeții verificați, e acum în `src/roadobs/manifest_io.py`. O folosesc E05 (`diag_v2_01`) și `coverage_at_k`. Am rerulat E05 pe RA-60 prin calea nouă și am comparat cu rezultatul comis:
- metrici, bootstrap, `per_image` și `per_component` identice, același hash de config, AP 78,04 %;
- diferă doar timpul CPU și un contor nou (`n_npz_sha_verified_at_read` = 120).

**5. P3.** Sampler-ul deschide acum doar orașele și ID-urile COCO ale rolului eșantionat; refuză cologne/tubingen, `train_val` și donorii TRAIN-CAL (7/7 refuzuri în test). Arborele de măști COCO e fixat prin SHA-256 `053003e6…` (19.485 fișiere, cât spune DEC-010).

**Teste și integritate:**
- `v2_traincal_regime` 126/126, `diag_v2_01` 21/21, `coverage_at_k` și `verify_hashes` trec.
- Arborele git e curat, iar coada GPU e goală.
- Bugete neschimbate: 3/9 LaF, 0/2 SELECT. 0 citiri CONFIRM, HOLDOUT sau SOS.
- Nu am atins `eval/`, `manifests/`, `protocol/`, `third_party/` sau `02_DOCUMENTATIE_ARTUR/`.

**Rămâne deschis:**
- **Corecția 5:** `scripts/v2_tiny_rgb_train.py`, cu `ForgeRun` ținut deschis toată rularea (DEC-009), hash-ul checkpoint-ului, setul de validare cu hash și un self-test pe toată calea de upload. Abia apoi jobul pilot `V2-06-tiny-detector` prin coadă.
- **Pentru Gemini:** builder-ul TRAIN-CAL v1 („618 lipiri feathered”) poate avea același defect de halo. Nu e în `scripts/`, deci nu l-am putut verifica.
- **Pentru Gemini:** rămâne nerezolvată erata P2 din auditul #73 (FP/cadru pentru `e02_flowclas_raw`).

**Pasul următor (iter #76):** auditul pe `36edbcd` și `636ef80`, apoi scriptul de antrenare cu self-test-ul lui și submit-ul pilotului din arbore curat. După el vine controlul nul, care trebuie făcut înaintea oricărei evaluări pe RA-60.
