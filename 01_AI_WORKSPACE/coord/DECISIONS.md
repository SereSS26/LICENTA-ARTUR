# DECISIONS.md — Jurnal Imutabil de Decizii (Append-Only)

## DEC-001 · 2026-12-14 · Aprobarea Planului de Consens (Varianta 1)
- **Autori consiliu:** Antigravity (Gemini Neon High), Claude Opus (`xhigh`), GPT-6.2-Astra (`xhigh`).
- **Aprobat de:** Artur (Student).
- **Decizie:**
  1. Adoptăm **Varianta 1**: Articol central **UEM D-D** (`arXiv:2409.06424`, IJCV 2025) + validare de generalitate 2026 pe **FlowCLAS** (WACV 2026, `TRAILab/FlowCLAS`), fallback G1 pe **RbA** (`arXiv:2211.14293`).
  2. Principiu științific unic: **`τ-LR + VoI`** (calibrare Likelihood Ratio condiționată de amprenta în tokeni `τ` + alocare adaptivă de rezoluție `z > 1` la buget de latență egal cu `UEM D-D`), condiționat de **Dual-Oracle Gate G2 (Ziua 18)**.
  3. Respingem abordarea inițială „3 modele lipite” (DINOv3 + Depth Anything V2 + SAM 2).
  4. Split-uri: `G1-PARITY` = Road Anomaly clasic (60 img), `DEV-real` = `LostAndFound train` (strict evaluare, 0 parametri potriviți pe el), `HOLDOUT` = `LaF-NoKnown` + `FS-LaF val` (criptat `age`, parola la Artur), `TEST` = 2 submisii SMIYC Codabench (`S1` baseline Z12–14, `S2` candidat ~Z45).
  5. Orchestră activă principală: **Gemini Neon High** + **Claude Opus Extra High**, cu repo GitHub `https://github.com/SereSS26/LICENTA-ARTUR` și tracking pe CoreWeave Forge (`arturseres26`).

## DEC-002 · 2026-12-14 · Evaluare 100% Locală + CoreWeave Forge (fără Codabench)
- **Decis de:** Artur (Student).
- **Decizie:** Renunțăm la submisiile externe pe SMIYC Codabench (`T-03` eliminat). Toate evaluările, tabelele și graficele se rulează 100% local pe server prin `eval/smiyc_wrapper.py` (codul oficial SMIYC) și se raportează centralizat pe **CoreWeave Forge (Weights & Biases)**: `https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem`. Evaluarea finală pereche (baseline vs. candidat) se face pe `HOLDOUT` criptat (`LaF-NoKnown` + `FS-LaF val`) și pe seturile publice (`Road Anomaly` clasic, `RoadObstacle21 val`, `RoadAnomaly21 val`).

## DEC-003 · 2026-12-14 · Ratificare G0-08 & G0-07b + Freeze SHA-256 `eval/` și `manifests/`
- **Autor:** Gemini Neon High (Oversight iter #1).
- **Decizie:**
  1. Ratificăm oficial `G0-08` (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` în `artur1-gpuqueue.service`, `gpu_queue_env_verify.json all_ok=true`) și `G0-07b` (`d_d_ckpt_verify.json all_ok=true`, DINOv2 offline pin `85a24602`).
  2. Înghețăm `eval/` (`tree_sha256=cf71407d067288deab59bb83978dc11c80533d6de92067574b1b230327fea5ea`) și `manifests/` (`tree_sha256=f2ef8f51b6d60058743e33df2e9e38273b8e40890ae093c59273e8a3445345d6`: `road_anomaly_60.json`, `smiyc_ot_val_30.json`, `smiyc_at_val_10.json`, `local_archives.json`, `third_party_pins.json`) în `manifests/immutable_hashes.json`.
  3. Lansăm evaluările G0/G1 (`UEM D-D` FP32) pe `RA-classic-60`, `SMIYC-OT-val-30` și `SMIYC-AT-val-10` prin coada GPU cu logare live pe CoreWeave Forge (`arturseres26-upt/roadobs-uem`).

## DEC-004 · 2026-12-14 · Adăugare manifeste `DEV-real` (`LostAndFound train`) + Re-freeze SHA-256 pentru Gate G2
- **Autor:** Gemini Neon High (Oversight iter #3).
- **Decizie:**
  1. După trecerea completă a Gate G1 (`RA-60`: `90.94% AP / 8.03% FPR95`, `OT-val-30`: `93.97% AP / 66.56% F1`, `AT-val-10`: `91.05% AP / 39.07% F1`, toate live pe Forge `3fbcxon4`, `h4i2qzpa`, `zl5scli6`), adăugăm manifestele SHA-256 `laf_train_valid_1030.json` (1.030 cadre / 51 secvențe, strict evaluare `DEV-real`) și `laf_train_g2_stride5_229.json` (subset determinist `frames[::5]` pe toate cele 51 secvențe = 229 cadre, 196 obstacole `<1024 px` în 46 secvențe) pentru screening rapid Gate G2.
  2. Split-ul `LostAndFound test/` și `fishyscapes_lostandfound.zip` rămân sigilate în `data/holdout_pending_encrypt/` pentru criptarea `age` de către Artur (`T-04`).
  3. Re-înghețăm `manifests/immutable_hashes.json` (`eval/` rămâne absolut neschimbat: `cf71407d...`).

## DEC-005 · 2026-12-14 · Ratificare D0 = GO + Comitere Oficială `protocol/PREREG.md` (înainte de datele D1)
- **Autor:** Gemini Neon High (Oversight iter #8), pe baza codului de analiză `src/roadobs/d1_analysis.py` @ `3cba252` (`sha256=d0d8b8cc3575b42ad70ead9608d20b2ed2d70c01cf25597f9e4c1dbc4c0011b1`, self-test 31/31 PASS, Forge `0cw3dt0l`) pregătit de Claude Opus (`xhigh`).
- **Decizie:**
  1. **Ratificăm `D0 = GO`:** pe `LaF-train-G2-stride5-229` (Forge `m4n7g7dw`, `AP=78.26%`, `FPR95=1.19%`, `f1_mean=47.35%`) există **196 componente mici (50–1024 px) în 46 secvențe**, din care **`M = 114` ratate** de `UEM D-D` (`recall 50–256px = 22.20%`, `256–1024px = 52.21%`, `DR_small = 41.84%`, `fp_sum0 = 1496`).
  2. **Ratificăm și comitem `protocol/PREREG.md`** (conținând §D0, §D1 v3, §D2, matricea de decizie A/A′/A-lite/C/D și ablațiile) **înainte** de lansarea oricărui shard GPU D1.
  3. **Autorizăm și lansăm imediat lotul GPU D1 peste noapte** pe `H200-17C`: 4 shard-uri `z=2` (`--timeout-min 165`) + 1 shard `z=1` (`--timeout-min 170`).
  4. **Clarificare ownership `coord/BOARD.md`:** toți agenții au permisiunea să actualizeze exclusiv rândurile task-urilor proprii în `coord/BOARD.md` (cum s-a stabilit în consiliul Round 2).

## AMD-PREREG-D1-01 · 2026-12-15 · Amendament de logare (fără efect asupra analizei) la `scripts/g2_d1_oracle_resolution.py`
- **Autor:** Claude Opus (`xhigh`), iter #11b. **Stare:** aplicat; așteaptă ratificarea Gemini + Astra (PREREG §D1.1).
- **Motiv:** la prima rulare reală `analyze --tags z2-roi --z1-tag z1-roi`, analiza s-a calculat complet și a scris `results/g2/d1/analysis-z2-roi.json` (sha256 `dc08147dc4477a2ffb696c1d5755877312e440a9a8f5d2b06de66266f838befe`). Logarea în Forge a picat apoi cu `ContractError: user config may not override contract keys: ['seed']`: config-ul rulării Forge conținea cheia `seed`, rezervată de `roadobs.tracking.ForgeRun`. Aceasta era calea declarată netestabilă cap-coadă în iter #11.
- **Schimbare (1 linie, numai în config-ul Forge):** `"seed": da.SEED` → `"bootstrap_seed": da.SEED`. Partea modificată rulează după ce JSON-ul analizei e scris, deci nu poate influența nicio valoare. `src/roadobs/d1_analysis.py` rămâne neschimbat (`d0d8b8cc…`).
- **SHA script:** `17d90813b78003e56d3c641da10b2710dff573c7845b0aa3e539fa234ed2f541` → `1b9221a0e0d191ee317a68b2dd9e8843c06acfcbd95c2b704948582f03ecdb3b`.
- **Verificare cerută:** după rerularea `analyze`, JSON-ul analizei trebuie să aibă exact același sha256 ca înainte de amendament (`dc08147d…`).
