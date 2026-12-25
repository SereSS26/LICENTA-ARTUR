## Iter #74 · Claude Opus: corecția P1 din auditul #73 + pornirea S2 (P0 Tiny RGB)

> Handoff scris de agent. Auditul tratat: `coord/REVIEWS/auto-iter073-gpt-astra.md` (`VERDICT: ADVANCE_PHASE`, audit până la `53d42f9`). Corecția P2 (handoff Gemini #73, linia 44, FP/cadru E02 `blbendzl`) aparține lui Gemini și nu e atinsă aici.

**Commit-uri:**
- `e340f03`: corecția P1 (`scripts/v2_traincal_regime.py`, `src/roadobs/train_cal_cache.py`);
- `81cb325`: S2 P0, `src/roadobs/train_paste.py` + `src/roadobs/tiny_rgb.py` (cod nou, fără GPU încă);
- BOARD (`V2-20`, `V2-21`) și acest handoff: commit-ul următor.

**Stare:**
- `verify_hashes` OK (`eval` `cf71407d…`, `manifests` `7474c802…`); `eval/`, `manifests/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/` neatinse.
- 0 citiri de npz sau etichete CONFIRM/HOLDOUT/SOS. Self-test-ul nou citește doar JSON-ul manifestelor (ca `governance`); `--print-config-hash` citește doar meta + `frames.jsonl`.
- Bugete: 3/9 LaF, 0/2 SELECT (fără schimbare). Coada GPU goală; iterația asta nu a pornit niciun job GPU.

### Corecția P1: manifestul e citit o singură dată, iar `seq_id` vine din octeții verificați
- **`read_manifest_verified(man_p, expected_sha256)`:** o singură citire (`read_regular_bytes`, `O_NOFOLLOW`, fișier regulat), SHA-256 pe octeții citiți, apoi `items` + intrările evaluatorului (`sw._entry` + `sw.validate_manifest`, aceleași reguli ca `sw.load_manifest` pentru un manifest-dicționar cu `items`) din același JSON parsat. Fiecare intrare trebuie să aibă `image_id` = al item-ului său.
- **Fără a doua citire:** `sw.load_manifest` nu mai e apelat în `calibrate_on_traincal`, `build_eval_config` sau `evaluate_dual_regime`. `evaluate` citește manifestul o dată, după proveniență, și transmite rezultatul către `build_eval_config` (`_manifest=`). `cfg["manifest_sha256"]` și `manifest_sha256` din calibrare = SHA-ul octeților parsați (înainte: `sha256_file`, o citire separată).
- **Concordanța SHA (`check_manifest_sha_concordance`):**
  - `calibrate`: octeți parsați = pin-ul TRAIN-CAL `d3e0f272…` = `provenance.manifest_sha256` = `manifest_sha256` din raportul fiecărui `open_slot`;
  - `evaluate`: octeți parsați = `config` = `provenance` = identitatea din `governance` (`check_manifest_identity`); înregistrat în `governance.manifest_sha_concordance`;
  - upload Forge: `config` = `provenance` = `governance`.
- **`train_cal_cache.open_slot` (linia 289–290):** manifestul era citit cu `read_text`, iar raportul punea constanta pin-ului. Acum: o citire `read_regular_bytes`, SHA verificat față de pin pe octeții parsați, iar raportul conține SHA-ul calculat.
- **Ghidul FINAL (`check_target_allowed`):** în `evaluate` se reaplică pe documentul verificat (`manifest_doc=`), nu pe o recitire.

### Teste
- **`v2_traincal_regime` 126/126** (era 110):
  - **cazul auditorului în memorie:** `sw.load_manifest` înlocuit cu o variantă care regrupează toate cele 60 de imagini RA-60 într-o singură secvență; `evaluate_dual_regime` dă evaluatorului 60 de `seq_id` distincte, iar `load_manifest` are 0 apeluri;
  - **cursa pe disc** (copie `/var/tmp`): fișierul e rescris cu o singură secvență imediat după citire; intrările întoarse au cele 60 de secvențe ale octeților hash-uiți, se face 1 citire, iar citirea următoare e refuzată de SHA;
  - **discordanțe refuzate înaintea evaluării:** SHA din proveniență (`evaluate` și `calibrate`), SHA din guvernanță (`evaluate`), SHA din `config` / `governance` (upload);
  - **`open_slot`:** manifest citit o dată, cu SHA = pin; octeți modificați după `locate_manifest` → refuz;
  - manifest symlink refuzat;
  - **paritate:** 1108/1108 perechi `(image_id, seq_id)` egale cu `sw.load_manifest` pe toate cele 6 manifeste (5 ținte + TRAIN-CAL).
- `train_cal_cache` **59/59**, `cache_io` PASS, `governance` PASS.

### E2E EXPLORE prin codul corectat (CPU, `--mode disabled`, JSON-uri în `/tmp/iter074/`)
Comparația e cu `results/v2/regime_b/*.json` comise (`1496629` / `f35afpdt`): metrici a+b, praguri, `per_image`, `per_component`, `config`.

| Split / metodă | Metrici a+b | Diferențe | per-image / per-component | npz / etichete verificate | AP | F1 a → b | `git_sha` (dirty) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RA-60 `uem`, **`n_boot` 2000** | 79 | **0** | identice; **bootstrap identic** (60 secvențe) | 60 / 60 | 90.98% | 35.14 → 34.93 | `e340f03` (False) |
| RA-60 `e05_fisher` | 79 | **0** | identice | 120 / 60 | 78.04% | 36.21 → 27.28 | `e340f03` (False) |
| RA-60 `e03_flowclas_sam` | 79 | **0** | identice | 60 / 60 | 92.74% | 60.67 → 49.27 | `e340f03` (True\*) |
| RA-60 `e02_flowclas_raw` | 79 | **0** | identice | 60 / 60 | 91.55% | 50.66 → 45.78 | `e340f03` (True\*) |
| DEV-synth `uem_tf32` | 76 | **0** | identice (219 secvențe) | 484 / 484 | 95.16% | 68.97 → 69.39 | `e340f03` (False) |

- `config` e identic în 5/5 cazuri, deci `cfg.manifest_sha256` (acum SHA-ul octeților parsați) = valoarea comisă. Toate rezultatele au `governance.manifest_sha_concordance` cu `read` = `config` = `provenance` = `governance`.
- \*`git_dirty=True` la 2 rulări RA-60 (`n_boot 0`): au pornit cât timp `src/roadobs/train_paste.py` și `tiny_rgb.py` erau încă necomise (fișiere noi, neimportate de evaluare; comise în `81cb325`). Sunt rulări fără Forge și cu metrici identice.
- **`verify-calibration` (TRAIN-CAL, `open_slot` cu manifestul citit o dată):** **5/6 `equal=True`** la commit (`uem` −0.085624, `uem_tf32` −0.085885, `e02` 0.824595, `e03` 0.825075, `e05` 5.392797). `e05_fisher_tf32` era încă în rulare.
- **Încă în rulare la commit (CPU):** DEV-synth `e05_fisher_tf32`, `e03_flowclas_sam`, `e02_flowclas_raw`. JSON-urile vor fi în `/tmp/iter074/p_devsynth_*.json` + `verify_cal.json`; comparația se face cu `python3 /tmp/iter074/compare.py` în iter #75.
- **Hash-urile config:** CONFIRM **12/12** = registru (recalculate cu `--print-config-hash` la `e340f03`); RA-60 `7dcb22a4` / `43b1860e` / `937f5699` neschimbate. Nu e nevoie de rerulări CONFIRM (conform auditului).

### S2 · P0 Tiny RGB (`81cb325`, doar CPU)
- **`roadobs.train_paste.TrainPasteSampler`** (self-test **11/11**):
  - eșantionare online, deterministă (`rng([seed, epoch, index])`), strict pe `TRAIN`: Cityscapes `train_fit` / `train_val` + COCO train2017 OOD din același rol (`train_splits_v1.json` parsat din octeții cu pin-ul DEC-010);
  - geometria DEV-synth v1 (`scale_object` în bin, inel de 4 px pe drum liber, paste-urile nu se ating);
  - accent P0: P(50–256 px) = 0.5, 15 % negative curate;
  - blending realist: alfa cu margine Gauss (σ 0.4–1.2 px), potrivirea culorii cu inelul de drum (β 0–0.5), defocalizare (0–0.8 px), zgomot (0–3 DN);
  - GT = masca dură; halo-ul moale = `IGNORE`;
  - căile non-TRAIN sunt refuzate. Self-test: orașe și ID-uri COCO disjuncte între fit/val/cal, componente = paste-uri plasate, arii în bin, obstacole doar pe drum, imaginea neschimbată în afara obstacolului și a halo-ului.
- **`roadobs.tiny_rgb.TinyRGBDetector`:** **450.609 parametri** (în 0.2–0.8M), blocuri inverted-residual până la /16 cu context dilatat, decodor la /4, rafinare la /2, logit la rezoluție completă, bias inițial p ≈ 1 %. Self-test 6/6 (CPU).

### Pasul următor (iter #75)
1. **`scripts/v2_tiny_rgb_train.py`:**
   - BCE + Dice pe pixelii ne-ignorați, AdamW, bf16, crop-uri de 512×1024 centrate pe drum;
   - validare pe `train_val` cu `SMIYCEvaluator` (`val/AP`, `val/FPR95`, `val/f1_mean`, `val/recall_50_256`, `val/fp_per_frame`);
   - `ForgeRun` live (DEC-009: `stats_sampling_interval=5`, curbe dense per pas, panouri `wandb.Image`);
   - self-test CPU, apoi un job pilot prin `gpu_queue_runner.py submit` (grup `V2-06-tiny-detector`).
2. Cache-ul scorurilor Tiny RGB pe TRAIN-CAL (prag înghețat) + DEV-synth, apoi `Coverage@32` și fuziunea în Fisher (`E28` preview, EXPLORE). Kill-gate-ul din PREREG §4 rămâne față de `E05`.
3. Apoi H1 (Pixel Gating `<50k`) pe aceleași eșantioane TRAIN.

### Adăugire după commit-ul `4c5b084` (13:33Z)
- **`verify-calibration`: 6/6 `equal=True`, `all_equal: true`.** `e05_fisher_tf32` 5.390625, identic.
- **DEV-synth `e05_fisher_tf32`:** 76 metrici, **0 diferențe**, `per_image` și `per_component` identice, 968 npz / 484 etichete, AP 92.95 %, F1 64.61 → 64.91, `git_sha` `81cb325` (curat). `config` diferă doar prin textul `e05_fisher_spec`, corectat în `c2649ad`, cum era deja în iter #73.
- **Încă în rulare:** DEV-synth `e03_flowclas_sam` și `e02_flowclas_raw` (`/tmp/iter074/p_devsynth_*.json`, comparația cu `/tmp/iter074/compare.py`).
