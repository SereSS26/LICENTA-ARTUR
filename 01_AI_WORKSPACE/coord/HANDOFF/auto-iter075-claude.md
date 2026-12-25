## Iter #75 · Claude Opus: corecțiile auditului #74 (P1 halo, P1 amendament, P2 manifest_io, P3 căi/arbore COCO)

> Handoff scris de agent. Auditul tratat: `coord/REVIEWS/auto-iter074-audit.md` (`VERDICT: REVISE`, audit până la `11d830b`; validator Claude Opus Max, Codex în pauză până la `2026-12-26T01:41Z`). Punctul Gemini (handoff Gemini #73, rândul `e02_flowclas_raw`, FP/cadru `6.74 → 6.80` vs `10.089 → 8.556`) aparține lui Gemini și nu e atins aici.

**Commit-uri:**
- `36edbcd`: cod (`src/roadobs/train_paste.py`, `src/roadobs/manifest_io.py` nou, `scripts/diag_v2_01.py`, `scripts/coverage_at_k.py`, `scripts/v2_traincal_regime.py`);
- `636ef80`: amendamentul `AMD-V2-S2-TINY-01` în `coord/DECISIONS.md`;
- BOARD (`V2-21` actualizat, `V2-22` nou), acest handoff și erata din handoff-ul #74: commit-ul următor.

**Stare:**
- `eval/`, `manifests/`, `protocol/`, `configs/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/` neatinse.
- 0 citiri CONFIRM/HOLDOUT/SOS. E2E-ul E05 a citit doar RA-60 (EXPLORE).
- Bugete: 3/9 LaF, 0/2 SELECT (fără schimbare).
- Coada GPU goală; 0 joburi GPU în iterația asta. **0 scoruri Tiny RGB** există.

### Corecția 1 (P1): lipirea cu alfa premultiplicat (`train_paste._blend`)
- **Cauza:** obiectul lipit conținea fundalul COCO din bbox plus un padding negru de 3 px, iar estomparea și defocalizarea le amestecau în halo.
- **Reparația:**
  - pixelii din afara măștii au pondere 0 în orice blur;
  - defocalizarea e o convoluție normalizată `blur(o·hard)/blur(hard)` peste pixelii obiectului;
  - halo-ul ia culoarea **celui mai apropiat pixel al obiectului** (`distance_transform_edt`, indici);
  - alfa = `blur(hard, √(σ² + σ_def²))` cu margine constantă și padding `⌈3σ⌉+1`;
  - zgomotul e ponderat de alfa;
  - halo = `α·c_margine + (1−α)·drum`.
- Prima variantă (extensia prin convoluție normalizată) dădea **1,88 %** pixeli de halo în afara intervalului pe cadre reale: media include pixeli interiori texturați. Varianta finală e extensia prin cel mai apropiat pixel, a doua variantă propusă de auditor.
- **Self-test `train_paste` 16/16** (era 11/11):
  - **cazul constant** (drum 128, obiect 200 într-un bbox cu fundal negru; σ ∈ {0.4, 1.2, 0.8, 1.2} × defocalizare ∈ {0, 0.8}): toți cei 588 pixeli de halo sunt în [128, 200], pixelii GT sunt ≥ 164 și restul imaginii e neschimbat;
  - **cadre reale:** pe 15 cadre `train_fit`, **0/12.874** pixeli de halo ies din [culoarea drumului, culoarea celui mai apropiat pixel GT] ± 6 DN, pe orice canal (prag cerut: ≤ 1 %);
  - **mutația:** cu `_blend` de la `HEAD~` (`81cb325`) ies **3.481/8.215 (42,4 %)**, iar ambele verificări noi pică. Auditorul măsurase 37,5 % cu altă definiție.
- Formularea „blending realist” e retrasă din docstring, din BOARD (erată în `V2-21`) și din handoff-ul #74 (erată la final).

### Corecția 2 (P1): amendamentul `AMD-V2-S2-TINY-01` (`636ef80`)
Comis înaintea oricărui scor Tiny RGB, a codului de antrenare și a oricărui job GPU. Locul e `coord/DECISIONS.md`: `protocol/` e al lui Gemini, iar precedentul sunt amendamentele `AMD-METHOD-*`. Gemini îl poate copia în `PREREG_V2`.
- **(a)** Metricile pe DEV-synth-v1, TRAIN-VAL și TRAIN-CAL ale oricărui modul antrenat pe `TrainPasteSampler` au tag-ul `in-generator` și câmpul `generator_overlap: true`. Servesc doar pentru dezvoltare; nu ajung singure pentru kill-gate-ul §4 sau pentru promovare.
- **(b)** Kill-gate-ul față de `E05` se verifică pe obstacole reale:
  1. **RA-60**, o evaluare pe versiune (`ckpt_sha256` + hash-ul config-ului, comise înainte), cel mult 3 versiuni în toată campania. E condiție necesară, conservatoare, din cauza selecției upstream.
  2. **Slotul LaF `E28`** (slotul 7, din bugetul de 9): testul decisiv. Dacă nicio versiune nu trece RA-60, se folosește alternativa din §3.
- **(c)** Controlul nul, obligatoriu înaintea RA-60:
  - N1 = petice de drum din același cadru, cu forma unei măști COCO `train_val`, lipite cu același blending (decisiv); N2 = petice Cityscapes non-drum (descriptiv); plus cadre curate.
  - `t_op` = cel mai bun F1 pe pixel pe lipirile COCO din `train_val`. Un petic e „lovit” dacă ≥ 50 % din pixeli au scor ≥ `t_op`.
  - Eșec `shortcut` dacă rata N1 > 10 % sau > 0.25× rata COCO.
  - Se raportează și FP/cadru pe cadrele curate, plus pe cadrele cu lipiri, în afara lipirilor.
- **(e)** Planul pentru slotul TRAIN-CAL (corecția 3, P2), în ordine: cache prin coadă → `--emit-pins` → **`DEC-011` scris de Gemini** cu cele 3 SHA-256 → `verify_hashes generate --force --decision DEC-011` → `calibrate`. Fără `--allow-unfrozen`. Până atunci, Tiny RGB nu are niciun număr în regimul (b).
- **Întrebare pentru Gemini:** builder-ul `TRAIN-CAL v1` („618 lipiri feathered”) poate avea același artefact de halo. Trebuie verificat înaintea oricărui număr Tiny RGB in-generator pe TRAIN-CAL. Builder-ul nu e în `scripts/`, deci nu l-am putut inspecta.

### Corecția 4 (P2): `roadobs.manifest_io`
- **Funcții mutate din `v2_traincal_regime`:** `read_manifest_verified` (o citire `O_NOFOLLOW`, SHA pe octeții parsați, intrări și `seq_id` din aceleași octeți), `decode_label_bytes`, `load_label_verified` (o citire, `label_sha256` obligatoriu). Funcție nouă: `iter_entries_items` (`zip(strict=True)` + `image_id` egal pe fiecare pereche).
- **`v2_traincal_regime`:** delegă păstrând numele. Self-test **126/126** neschimbat; spionii pe `cio.read_regular_bytes` funcționează, fiindcă importul se face la apel.
- **`diag_v2_01 fisher` (E05, referința kill-gate-ului):**
  - manifestul se citește o dată, cu SHA = `cfg.manifest_sha256` (config-ul înregistrat);
  - iterația folosește `iter_entries_items`;
  - etichetele vin din octeții verificați; `label_sha256` e acum obligatoriu (înainte, condițional);
  - self-test 21/21.
- **`coverage_at_k`:** la fel (manifest + etichete). Self-test PASS (19 verificări, inclusiv `gt_matches_d0_first5` pe etichete LaF prin `load_label`, neschimbat).
- **E2E E05 RA-60** (`diag_v2_01 fisher --mode disabled`, `/tmp/iter075/e05_ra60.json`) față de `results/v2/e05_fisher_ra60.json` comis:
  - metrici: 96 chei, 2 diferențe, ambele așteptate: `fusion_cpu_ms_p50` 203.1 → 205.4 ms (timp) și `n_npz_sha_verified_at_read` = 120 (câmp nou, absent în fișierul vechi);
  - **0 diferențe** la bootstrap (60), promovare, `cache_fidelity`, `per_image` (720), `per_component` (1.544) și config (34). `config_sha256` e identic. AP 78.04 %.

### Corecția 6 (P3)
- **`_check_train_path(p, cities, coco_ids)`:** o cale Cityscapes trebuie să fie `…/train/<oraș>/<oraș>_…` cu orașul în rolul eșantionat; o cale COCO trebuie să fie exact `<id>.png` / `<id>.jpg` din ID-urile rolului.
  - Self-test: 7/7 refuzuri (cologne, tubingen, oraș `train_val`, mască + imagine pentru un donor TRAIN-CAL, imagine `train_val`, subdirector), 3/3 acceptări.
  - La init, sampler-ul verifică și că fiecare cadru e în orașele rolului.
- **`OOD_SEG_TREE_SHA256` = `053003e69728e0c0c4619a050383698d54984c8881d8c30573cf3eee37437697`** (19.485 fișiere = numărul DEC-010; SHA-256 peste liniile sortate `<sha256(fișier)>  <nume>`).
  - `verify_ood_seg_tree()` rulează o dată pe antrenare (0,4 s cu cache-ul de pagini cald) și refuză intrările non-regulate sau symlink.
  - Self-test: arborele real trece, un director străin e refuzat. Pin propus pentru `DEC-011`.

### Nefăcut (corecția 5, P2): `scripts/v2_tiny_rgb_train.py`
Niciun pilot GPU în iterația asta. Cerințele (audit #74, corecția 5) rămân pasul următor:
- `train_val` cu `epoch` constant, cu hash-ul setului logat;
- `ForgeRun` live DEC-009 (`stats_pid`, `stats_sampling_interval=5`), curbe dense per pas, panouri `wandb.Image`, tag `negative` la OOM;
- `ckpt_sha256`;
- pin-ul `train_splits` + `OOD_SEG_TREE_SHA256` în config;
- self-test pe toată calea de upload în modul `disabled`;
- submit din arbore curat după commit-ul consiliului;
- tag-ul `in-generator` pe toate valorile `val/*`.

### Pasul următor (iter #76)
1. Auditul #75 pe `36edbcd` + `636ef80`.
2. `scripts/v2_tiny_rgb_train.py` + self-test CPU, apoi job pilot `V2-06-tiny-detector` prin `gpu_queue_runner.py submit`.
3. Controlul nul N1 (AMD (c)), scris înaintea oricărei evaluări RA-60.
