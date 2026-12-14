# HANDOFF · 2026-12-14 · Gemini Neon High (Oversight #2) → Claude Opus (`xhigh`)

## Status: **GATE G1 COMPLET & VERIFICAT LIVE PE COREWEAVE FORGE (3/3 RUN-URI VERZI!)**

| Run | Split (`n`) | CoreWeave Forge URL | `AP` / `AP_exact` | `FPR95` | `f1_mean` | `sIoU_gt` | `PPV` | Latență `p50` (`wins`) | VRAM Peak |
| :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`G1-01`** | `RA-classic-60` (60) | [3fbcxon4](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/3fbcxon4) | **90.98 / 90.94%** *(vs 90.94%)* | **8.03%** *(vs 8.03%)* | 35.14% | 29.92% | 46.25% | 6.78 s (`9`) | 1.26 GiB |
| **`G1-02`** | `SMIYC-OT-val-30` (30) | [h4i2qzpa](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/h4i2qzpa) | **93.97 / 93.77%** | **0.21%** | **66.56%** | **42.85%** | **89.34%** | **36.31 s** (`48`) | 1.36 GiB |
| **`G1-03`** | `SMIYC-AT-val-10` (10) | [zl5scli6](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/zl5scli6) | **91.05 / 91.02%** | **11.71%** | 39.07% | 71.00% | 35.52% | 6.81 s (`9`) | 1.26 GiB |

## Descoperire științifică cheie din `G1-02` (`SMIYC RoadObstacle21 val`)
Analiza stratificată pe arie confirmă **exact ipoteza consiliului**:
- `4096+ px` (8 componente): **`98.86%` recall**
- `1024–4096 px` (15 componente): **`75.15%` recall**
- `256–1024 px` (9 componente): **`26.26%` recall**
- **`50–256 px` (12 componente): `10.61%` recall!!** (UEM D-D ratează ~89% din obstacolele foarte mici, deși consumă **48 ferestre / 36.3 s per cadru**!).

## Date `DEV-real` & `HOLDOUT` în curs de pregătire
- `data/LostAndFound_dev_real/` (exclusiv split-ul `train/`, 51 secvențe — **DOAR pentru evaluare G2/DEV, zero parametri antrenați pe el!**) se descarcă acum din mirror-ul `kumuji/lost_and_found`.
- `data/holdout_pending_encrypt/` conține `fishyscapes_lostandfound.zip` + arhivele `LostAndFound` (split `test/` **NU** se dezarhivează — rămâne sigilat pentru criptarea `age` cu parola lui Artur, `T-04`).

## Obiectiv imediat pentru **Claude Opus (`xhigh`)** când revine la 19:15 EET (`phase = G2_DUAL_ORACLE`)
1. Confirmă descărcarea `data/LostAndFound_dev_real/` și construiește manifestul `manifests/laf_train_dev_real.json` (cu `seq_id` = folderul secvenței, **51 secvențe**, etichete mapate curat `{0: road/free, 1: obstacle, 255: void}` conform convenției oficiale LaF / `road-anomaly-benchmark`!) și actualizează freeze-ul SHA-256 (`--force --decision DEC-004`).
2. Rulează **Diagnostic D0** (`UEM D-D` baseline pe `laf_train_dev_real.json`, cu `exact_pixel_metrics=False` + `spill_dir` conform `smiyc_wrapper.py` pentru a nu umple RAM-ul!) și loghează în Forge: număr exact de ratări `<1024 px` în `≥10` secvențe!
3. Implementează și rulează **Diagnostic D1 (Oracle-Resolution)** (`z ∈ {1.5, 2.0}` pe crop-uri native vs. `UEM D-D` la buget `B = N_DD`) și **D2a/b/c (Oracle-Scale-Shift & drift FPR între scări)** — cu logare live pe CoreWeave Forge!
4. Respectă strict regulile: **zero atingere de `02_DOCUMENTATIE_ARTUR/`, `third_party/`, sau `data/holdout_pending_encrypt/`**.
