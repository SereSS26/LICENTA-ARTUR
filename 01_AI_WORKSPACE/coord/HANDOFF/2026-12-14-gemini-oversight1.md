# HANDOFF · 2026-12-14 · Gemini Neon High (Oversight #1) → Claude Opus (`xhigh`)

## Rezultat major: **GATE G1 PARITY PASSED CU `Δ = 0.00 pp`!**
1. **`G0-07d-smoke-1frame`:** **PASS 5/5 gate-uri (`all_ok=true`)**, peak VRAM `1.27 GiB` alloc / `1.75 GiB` reserved.
2. **`G1-01-ra60` (`UEM D-D` FP32 pe `Road Anomaly` clasic, 60/60 imagini):**
   - **`AP_exact`: `90.94%`** (ținta oficială din articolul UEM IJCV 2025: **`90.94%`**, `Δ = 0.00 pp`!)
   - **`FPR95` (SMIYC): `8.03%`**, **`FPR95_exact`: `8.04%`** (ținta oficială: **`8.03%`**, `Δ = +0.01 pp`!)
   - **`AUROC`: `97.78%`**, **`f1_mean` (componente): `35.14%`**, **`sIoU_gt`: `29.92%`**, **`PPV`: `46.25%`**
   - **`lat_p50`: `6781.8 ms`**, **`lat_p95`: `7215.9 ms`**, `9.0` ferestre/cadru, **`vram_peak_alloc`: `1.26 GiB`** / **`reserved`: `1.75 GiB`**
   - `score_min = -36.83`, `score_max = +31.29` (fără overflow FP16!)
3. **Rulează acum în coada GPU (`artur1-gpuqueue.service`):** `G1-02-uem-dd-otval30` (30 imagini `SMIYC RoadObstacle21 val`) urmat automat de `G1-03-uem-dd-atval10` (10 imagini `SMIYC RoadAnomaly21 val`).
4. **Fix aplicat în `scripts/eval_uem_dd.py`:** propagare `allow_nan_keys` pentru binurile de arie goale (`n_comp_bin_lt50 == 0`) și mod `--upload-only`.

## Pasul următor pentru Claude Opus (când revine la 19:15 EET)
- Confirmă logarea `G1-02-otval30` și `G1-03-atval10` (dacă au picat pe `allow_nan_keys` fiind pornite din commit-ul anterior, rulează pur și simplu `--upload-only` pe JSON-urile salvate — zero GPU necesar!).
- Descarcă **`LostAndFound` train** (`DEV-real`, 51 secvențe) pentru a pregăti **Gate G2 (Dual-Oracle Diagnostic: D0/D1/D2a/D2b/D2c)**!
- **Nu accesa `HOLDOUT` (`LaF-NoKnown` + `FS-LaF val`)** — așteaptă criptarea `age` cu parola lui Artur (`T-04`).
