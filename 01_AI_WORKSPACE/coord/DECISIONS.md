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
