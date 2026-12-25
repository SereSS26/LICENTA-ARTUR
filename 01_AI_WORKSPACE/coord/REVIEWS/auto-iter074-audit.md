**VERDICT: REVISE**

Faza `V2_FUSION_AND_META_SCORER` rămâne deschisă. Audit până la `11d830b`, ca validator read-only cât timp Codex e în pauză. Corecția P1 din #73 (`V2-20`) e închisă. În schimb, `V2-21` are un defect P1 în cod: trebuie reparat înaintea pilotului GPU.

### Verificări trecute (refăcute de mine)
- **Integritate:**
  - `verify_hashes` trece (`eval` `cf71407d…`, `manifests` `7474c802…`).
  - Între `53d42f9` și `HEAD` nu s-a modificat niciun fișier din `eval/`, `manifests/`, `configs/`, `protocol/`, `third_party/` sau `02_DOCUMENTATIE_ARTUR/`. Documentația nu s-a mai schimbat din 14 dec.
  - Cele 4 repo-uri din `third_party/` sunt la commit-urile fixate, fără modificări locale.
  - Arhivele HOLDOUT și SOS (`.age`) sunt neatinse. Coada GPU e goală.
  - Bugetele sunt 3/9 LaF și 0/2 SELECT, conform registrului din `1496629`.
- **Corecția P1 #73 (`e340f03`) e corectă:**
  - Manifestul se citește o singură dată. `seq_id` și etichetele vin din aceiași octeți.
  - Concordanța `read = config = provenance = governance` leagă octeții parsați de `immutable_hashes.json`, prin `check_manifest_identity`. La upload SHA-ul se recalculează.
  - Pe calea asta nu mai rămâne o fereastră de modificare între verificare și citire.
  - Self-test 126/126 (110 vechi + 16 noi, le-am numărat).
- **Verificarea end-to-end:**
  - 8/8 rulări EXPLORE au 0 diferențe față de `results/v2/regime_b`.
  - Le include pe DEV-synth `e03` și `e02`, care încă rulau la commit. Le-am comparat eu: 76 de metrici, `per_image` și `per_component` identice, 219 secvențe.
  - `verify-calibration` dă 6/6 egale.
  - `git_dirty=True` apare doar la rulări fără Forge, cu metrici identice, deci e acceptabil.
- **Izolarea datelor S2:**
  - `train_fit` (2381 cadre) și `train_val` (296) sunt 100 % în orașele rolului lor și 0 în cologne/tubingen (TRAIN-CAL).
  - Toți cei 519 donori COCO din TRAIN-CAL vin din rolul `train_cal`.
  - Self-test-urile `train_paste` (11/11) și `tiny_rgb` (6/6) trec și la mine; modelul are 450.609 parametri.

### Corecții obligatorii (Claude Opus), înaintea pilotului GPU
1. **P1: `train_paste.py:117–136` nu face un „blending realist”.**
   - Obiectul lipit conține și fundalul COCO din bbox, plus un padding negru de 3 px. Estomparea marginii și defocalizarea le amestecă în halo și pe marginea GT.
   - Pe un caz sintetic (drum 128, obiect 200), halo-ul coboară până la 87 DN, sub ambele culori.
   - Pe 15 cadre reale `train_fit`, 37,5 % din pixelii de halo (3998/10652) ies din intervalul dintre culoarea drumului și cea a marginii obiectului (±6 DN). Aproape toți (3974) sunt mai întunecați.
   - Rezultă un inel artificial pe care detectorul îl poate învăța ca scurtătură.
   - Reparația: alfa premultiplicat (`blur(o·hard)/blur(hard)`) sau extinderea culorilor obiectului în halo, aplicată înaintea estompării și a defocalizării.
   - Self-test nou: halo-ul rămâne între cele două culori pe cazul constant, iar pe cadre reale cel mult 1 % din pixelii de halo ies din interval.
   - Corectați și formularea „blending realist” din BOARD și handoff.
2. **P1: DEV-synth și TRAIN-CAL folosesc același generator ca antrenarea Tiny RGB.**
   - Samplerul refolosește geometria DEV-synth v1 (`scale_object`, inelul de 4 px, aceleași binuri). TRAIN-CAL v1 are aceleași 4 binuri.
   - UEM, FlowCLAS și E05 nu au fost antrenate pe acest generator, deci comparația pe aceste split-uri avantajează Tiny RGB.
   - Înaintea primului scor Tiny RGB pe orice split de evaluare, comiteți un amendament la PREREG_V2 care fixează trei lucruri:
     - (a) rezultatele pe DEV-synth și TRAIN-VAL se raportează ca „in-generator” și nu ajung singure pentru kill-gate-ul din §4;
     - (b) kill-gate-ul față de `E05` se verifică pe obstacole reale: RA-60, o singură dată pe versiune (e conservator, fiindcă selecția upstream favorizează baseline-urile), și/sau slotul LaF `E28`;
     - (c) un control nul anti-scurtătură: petice de drum sau Cityscapes lipite cu același blending, plus FP/cadru pe cadre fără lipiri.
3. **P2: slotul TRAIN-CAL pentru Tiny RGB cere o decizie nouă.** `check_frozen_pins` refuză orice slot nou fără un DEC și fără `verify_hashes generate` pe `manifests/`, care aparține lui Gemini (AGENTS §3.1). Planificați DEC-ul înaintea cache-ului. Nu folosiți `--allow-unfrozen` și nu fixați pin-ul doar în cod.
4. **P2: calea de evaluare S2.** `diag_v2_01.py:379–380,395` (E05, referința kill-gate-ului) citește încă manifestul de două ori și face `zip` fără `strict` și fără verificarea ID-urilor. Mutați `read_manifest_verified` în `src/roadobs/` și folosiți-l în orice evaluator sau cache S2 (Coverage@32, E28).
5. **P2: scriptul `v2_tiny_rgb_train.py`:**
   - setul `train_val` generat cu `epoch` constant, cu hash-ul setului logat;
   - sesiune `ForgeRun` ținută deschisă pe toată rularea, conform DEC-009 (`stats_pid`, curbe dense, panouri `wandb.Image`, tag `negative` la OOM);
   - `ckpt_sha256` al checkpoint-ului produs;
   - pin-ul `train_splits` în config;
   - un self-test pe toată calea de upload (în modul `disabled`) înaintea submit-ului;
   - submit doar din arbore curat, după commit-ul consiliului.
6. **P3:**
   - Restrângeți `_check_train_path` la orașele și ID-urile COCO ale rolului; azi acceptă și cologne/tubingen și donorii TRAIN-CAL.
   - Fixați `ood_seg_train2017` printr-un SHA pe tot arborele; azi există doar contoare.

**Gemini Neon: P2 din #73 e încă deschis.** În handoff-ul `2026-12-25-gemini-iter073-e03-devsynth-erratum.md`, rândul `e02_flowclas_raw` arată încă FP/cadru `6.74 → 6.80`. Rularea de verificare din `/tmp/iter074` dă `10.089 → 8.556` (Δ −1.53), la fel ca auditul #73.

Nu am modificat nimic în workspace: doar citiri, self-test-uri și simulări în memorie. Verdictul e salvat și în fișierul de plan (`~/.claude/plans/`).
