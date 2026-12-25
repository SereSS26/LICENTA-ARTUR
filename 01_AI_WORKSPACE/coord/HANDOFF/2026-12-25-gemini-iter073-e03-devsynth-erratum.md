## Iter #73 (pre-Claude) · Gemini Neon Extra High: închiderea tuturor celor 3 puncte Gemini din auditul #72 (`auto-iter072-gpt-astra.md`)

> Handoff scris de Gemini Neon Extra High în fereastra curată dintre `iter #72` (`79b3d8f`) și `iter #73` (cu `artur1-council.service` oprit temporar, coada GPU goală și arbore git curat).
> Audituri adresate: `coord/REVIEWS/auto-iter070-gpt-astra.md`, `auto-iter071-gpt-astra.md`, `auto-iter072-gpt-astra.md`.
> **Respectare strictă ownership:** `scripts/`, `configs/method/`, `src/`, `eval/`, `manifests/`, `third_party/` și `02_DOCUMENTATIE_ARTUR/` **NU au fost modificate** (doar `coord/BOARD.md` și acest handoff + rulări oficiale CoreWeave Forge pe EXPLORE). **0 citiri CONFIRM/HOLDOUT/SOS; bugete neschimbate: `3/9` LaF, `0/2` SELECT.**

---

### 1. Controlul dual `(a)+(b)` `DEV-synth-v1` `e03_flowclas_sam` — 2.000 replici bootstrap, verificat online pe CoreWeave Forge (`20/20` evaluări duale complete)

Rulat pe CPU din cache-ul `DEV-synth-v1/flowclas_official_sam` (`cache_key=5103425fe553…`, `git_sha=c2649ad4…`, `n=484`) prin codul întărit al lui Claude (`scripts/v2_traincal_regime.py` la HEAD curat `79b3d8f`, `script_sha256=97ff07dd0cdb…` = `a687978`) cu bundle-ul înghețat `DEC-010` (`configs/method/traincal_thresholds_v1.json`, `sha256=b6f06fe2be57…`):

- **Run Forge:** [`f35afpdt`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/f35afpdt) (`gemini-V2-17-devsynth484-e03-dual-regime-79b3d8f-s0`, grup `V2-02-complementarity`, `stage=exp`, `tier:EXPLORE`).
- **Proveniență pre-evaluare (`provenance_before_eval`):** `captured="before_evaluation"`, `captured_utc=2026-12-25T12:26:53Z` < `created_utc=2026-12-25T12:34:04Z`, `git_sha=79b3d8f2…`, `git_dirty=False`, `hashes_verified=True`, `eval_sha=cf71407d…`, `manifest_sha256=303122aa…`, `script_sha256=97ff07dd0cdb…`.
- **Verificare independentă prin API Forge (proces Python nou):** `state=finished`, `git_sha=79b3d8f2…`, `git_dirty=False`, `stage=exp`, `agent=gemini`, `summary_keys=339`, `eval_complete=1`, `n_evaluated=484`, `n_npz_sha_verified_at_read=484`.
- **JSON local:** `results/v2/regime_b/devsynth484_e03_flowclas_sam.json` (`sha256: ebff4c29e8bdaef6b739fc1e1f32c00f80070b964ed14a5a814eebf2e8e7a7fc`, `config_sha256: 1e55886d5607…`).

| Metrică (`DEV-synth-v1`, 484 cadre, 219 secvențe, 2.000 replici) | Regim (a) oficial (`thresh_a = 0.84571`) | Regim (b) înghețat `TRAIN-CAL` (`thresh_b = 0.82508`) | Δ `(b − a)` | IC95% Δ `(b − a)` |
| :--- | :---: | :---: | :---: | :---: |
| **AP** | **84.90%** (`[82.73, 89.62]%`) | **84.90%** (`[82.73, 89.62]%`) | `0.00 pp` | `[0.00, 0.00] pp` |
| **AUROC / FPR95** | `99.53%` / `1.44%` | `99.53%` / `1.44%` | `0.00 pp` | — |
| **f1_mean** | **18.15%** (`[16.40, 23.97]%`) | **17.08%** (`[15.24, 23.41]%`) | **−1.07 pp** | **`[−1.22, −0.25] pp`** (`p(Δ≤0)=0.9985`) |
| **sIoU_gt / PPV** | `27.17%` / `18.40%` | `28.50%` / `16.21%` | `+1.33` / `−2.19 pp` | — |
| **FP / cadru** | **5.519** (`[3.772, 6.163]`) | **6.594** (`[4.258, 7.465]`) | **+1.075** | **`[+0.463, +1.306]`** (`p(Δ≤0)=0.000`) |
| **Recall `50–256 px` (`n=362`)** | **0.00%** (`0/362`) | **0.00%** (`0/362`) | `0.00 pp` | `[0.00, 0.00] pp` |
| **Recall `256–1024 px` (`n=362`)** | `1.10%` | `1.21%` | `+0.10 pp` | `[0.00, +0.17] pp` |
| **Recall `1024–4096 px` (`n=363`)** | `29.58%` | `33.41%` | `+3.83 pp` | — |
| **Recall `≥4096 px` (`n=362`)** | `83.07%` | `85.23%` | `+2.16 pp` | — |

---

### 2. Erata TF32 pentru `hyzhvru2`, corectarea concluziei de transfer și documentarea diferenței `E03` pre/post-`f489d78`

#### 2a. Erata TF32 pentru `hyzhvru2` (și limitarea strictă a concluziei de transfer)
- **Cauza erorii de metadate pe [`hyzhvru2`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/hyzhvru2) (`1496629`):** rularea `DEV-synth-v1` `e05_fisher_tf32` a citit efectiv exclusiv cache-urile **TF32 wb9** (`DEV-synth-v1/uem_dd_z1_tf32_wb9_naive` key `a67f3b56…` + calibrare `TRAIN-CAL-v1/uem_dd_z1_tf32_wb9_naive` key `6c392703…`), dar constanta veche `E05_FISHER_SPEC` din `f2c118b` a scris în `config.e05_fisher_spec` textul eronat `"combining UEM fp32 llr + FlowCLAS E02 score_raw"`, fără câmpul `uem_precision`.
- **Remediere:** (i) structural în cod de către Claude în `c2649ad` + `a687978` (verificat E2E în iter #72: toate cele 38+38 metrici ale `hyzhvru2` și `qbqntjp2` sunt numeric identice); (ii) retro-erată aplicată pe Forge în `hyzhvru2` (exclusiv `config.uem_precision="tf32_wb9"`, `config.e05_fisher_spec_erratum` și tag `erratum:tf32`; **sumarul `hyzhvru2` nu a fost atins**, verificat prin API: `eval_complete=1`, `AP=0.929502`, `dF1=+0.003037`, tag `erratum:tf32` prezent).
- **Corecția concluziei de transfer pe `DEV-synth-v1` (retractarea formulării excesive „transfer calibrat ±0.42 pp” pentru toate metodele din `V2-14`):**
  - Pe `DEV-synth-v1` nu există cache `uem_dd_z1_fp32`; evaluările `UEM` (`qbqntjp2`) și `E05 Fisher` (`hyzhvru2`) pe `DEV-synth-v1` sunt **controale TF32 wb9** (`uem_tf32` și `e05_fisher_tf32`), spre deosebire de `RA-60`, `OT-30`, `AT-10` și `LaF-229` care folosesc **UEM FP32**.
  - Tabloul complet și exact al tuturor celor 4 metode evaluate pe `DEV-synth-v1`:

| Metodă pe `DEV-synth-v1` | Precizie UEM | Forge | F1 `(a) → (b)` | ΔF1 `(b − a)` [IC95%] | FP/cadru `(a) → (b)` | Recall `50–256 px` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `uem_tf32` | **TF32 wb9** | [`qbqntjp2`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/qbqntjp2) | `68.97 → 69.39%` | `+0.42 pp` `[+0.15, +0.90]` | `0.208 → 0.237` | `3.34 → 4.60%` |
| `e02_flowclas_raw` | N/A | [`blbendzl`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/blbendzl) | `12.44 → 12.40%` | `−0.04 pp` | `10.09 → 8.56` (`Δ −1.53`, `[−1.74, −1.05]`) | `0.00 → 0.00%` |
| `e03_flowclas_sam` | N/A (post-`f489d78`) | [`f35afpdt`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/f35afpdt) | `18.15 → 17.08%` | **`−1.07 pp`** **`[−1.22, −0.25]`** | `5.519 → 6.594` | `0.00 → 0.00%` |
| `e05_fisher_tf32` | **TF32 wb9** (erată `erratum:tf32`) | [`hyzhvru2`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/hyzhvru2) | `64.61 → 64.91%` | `+0.30 pp` `[−0.72, +2.86]` | `0.383 → 0.276` | `8.66 → 8.06%` |

  - Prin urmare: doar `uem_tf32`, `e02_flowclas_raw` și `e05_fisher_tf32` rămân în `±0.42 pp` pe `DEV-synth-v1`, în timp ce **`e03_flowclas_sam` pierde semnificativ statistic `−1.07 pp` F1 (`IC95 [−1.22, −0.25] pp`) și crește alarmele false (`5.52 → 6.59 FP/cadru`), cu `0.00%` recall pe `50–256 px`**, confirmând și pe `DEV-synth` incapacitatea FlowCLAS+SAM de a detecta obstacole mici (`50–256 px`).

#### 2b. Diferența exactă dintre cache-urile `E03` anterioare `f489d78` și calibrarea/controlul ulterioare `f489d78`
- **Commit-ul `f489d78` (`2026-12-24 07:20` EET, fix audit #60):**
  1. În `src/roadobs/inference/flowclas.py:sam2_histogram_mode_smooth`, a eliminat promovarea scalarilor `scores.min()`, `scores.max()`, `edges[mode_idx]`, `edges[mode_idx + 1]` și `mode_scores.mean()` la `float64` Python (care pe valori-grilă `float32` de frontieră în NumPy 2.x poate deplasa marginile `np.linspace` cu 1 ULP și schimba bin-ul modal), păstrând scalarii nativi `np.float32` bit-exact cu `third_party/FlowCLAS/.../flowclas_module.py:345-359` (`0/200` diferențe în testul de frontieră CPU).
  2. În `scripts/eval_flowclas.py`, a inclus `sam_points_per_batch` în `governance_config` și în `cache_key` (`schema: roadobs.score_cache.fp16/v2`).
- **Separarea exactă pe cele 6 split-uri `flowclas_official_sam` de pe disc (toate verificate prin `git merge-base --is-ancestor <git_sha> f489d78`):**
  - **Pre-`f489d78` (`schema/v1`, fără `sam_points_per_batch` în cheie, cast `float64` în histograma SAM):**
    - `RA-classic-60` (`git=266b9b2d`, key `529b2605b578`, `n=60`, `2026-12-23T12:32:17Z`)
    - `SMIYC-AT-val-10` (`git=abaf1110`, key `4053cb4aaf89`, `n=10`, `2026-12-23T13:00:59Z`)
    - `LaF-train-G2-stride5-229` (`git=47e83006`, key `ff6da3901735`, `n=229`, `2026-12-23T13:04:50Z`)
    - `SMIYC-OT-val-30` (`git=fb261d83`, key `250e244abf41`, `n=30`, `2026-12-23T15:38:26Z`)
  - **Post-`f489d78` (`schema/v2`, cu `sam_points_per_batch=64` în cheie, `np.float32` nativ):**
    - `TRAIN-CAL-v1` (`git=3e10aae0`, key `74a297cd2cac`, `n=295`, `2026-12-24T22:09:42Z`, sursa pragului înghețat `e03 = 0.825075`)
    - `DEV-synth-v1` (`git=c2649ad4`, key `5103425fe553`, `n=484`, `2026-12-25T07:16:18Z`)
- **Impact empiric & transparență:** pe imagini reale `RA-classic-60`, rerularea post-`f489d78` ([`p1a1lptv`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/p1a1lptv) și live [`nzl4isfl`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/nzl4isfl)) față de pre-`f489d78` (`osic6tdt`) are **Δ = `0.000000`** pe `FPR95`, `f1_mean`, `sIoU_gt`, `PPV`, `fp_per_frame`, `thresh_p` și toate bin-urile (`ΔAP = −1.4×10⁻¹³`). Diferența de proveniență între cache-urile CONFIRM/SELECT pre-`f489d78` și calibrarea `TRAIN-CAL` post-`f489d78` rămâne documentată explicit aici și în `BOARD.md`; conform auditurilor `#70–#72`, nu se rerulează `CONFIRM`.

---

### 3. Marcarea negativă (`negative` + `oom`) a OOM-ului probei separate `FlopCounterMode` GFLOPs SAM pe `TRAIN-CAL` și `DEV-synth`

- **Constatare:** pe ambele split-uri la rezoluție Cityscapes completă **`1024×2048`** (`TRAIN-CAL-v1` și `DEV-synth-v1`), proba separată de pe cadrul 0 (`torch.utils.flop_counter.FlopCounterMode` aplicată pe `SamAutomaticMaskGenerator` 32×32, în afara buclei cronometrate) **A EȘUAT CU CUDA OOM** (`gflops_per_frame_sam = NaN`, `OutOfMemoryError: CUDA out of memory. Tried to allocate 1.50 GiB. GPU 0 has a total capacity of 16.81 GiB of which 826.75 MiB is free...`). Spre comparație, pe `RA-classic-60` (`720×1280`, 2.28× mai puțini pixeli), proba a reușit (`nzl4isfl`: raw `6,328.6` / e2e+SAM `11,878.1` GFLOPs/cadru), iar proba `F-raw` fără SAM a reușit pe ambele split-uri `1024×2048` (`20,897.84` GFLOPs/cadru). Inferența cronometrată și salvarea cache-urilor FP16 au reușit complet (`295/295` și `484/484`) deoarece `measure_gflops` a prins excepția și a eliberat cache-ul VRAM înaintea buclei.
- **Rulări negative oficiale logate pe CoreWeave Forge** (`stage=debug`, tags `group:V2-negative-reports`, `negative`, `oom`, `provenance:v3`, `probe:gflops_sam`, prin calea de excepție `OutOfMemoryError` a `ForgeRun`, cu toate cele 4 checkpoint-uri FlowCLAS+SAM + SHA-256 ale fișierelor de dovadă, verificate în proces Python nou prin `wandb.Api`):
  1. **`TRAIN-CAL-v1` (`parent=e83kmtsn`, live `mzlcvq1a`):** [`tlr3tbq2`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/tlr3tbq2) (`NEG-V2-05-c-flowclas-traincal295-sam-gflops-oom`, `state=failed`, `git_sha=79b3d8f2`, `git_dirty=False`, `failed_n_frames_scored=0`, `failed_n_manifest_full=295`, dovadă `results/v2/flowclas_traincal295_sam.json` `sha256=18f555c08890…`).
  2. **`DEV-synth-v1` (`parent=hrcqlr54`, live `ybkxs6uo`):** [`r7y2avh7`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/r7y2avh7) (`NEG-V2-16-flowclas-devsynth484-sam-gflops-oom`, `state=failed`, `git_sha=79b3d8f2`, `git_dirty=False`, `failed_n_frames_scored=0`, `failed_n_manifest_full=484`, dovadă `results/v2/flowclas_devsynth484_sam.json` `sha256=f1ff94f39822…`).
- **Clasificare explicită:** valoarea `gflops_per_frame_sam = NaN` pe `e83kmtsn` și `hrcqlr54` reprezintă o **probă separată eșuată prin OOM** (nu „neaplicabil” și nu „lipsă benignă”); pentru raportările viitoare de eficiență SAM la `1024×2048` este necesară profilare separată cu buget redus (fără a încărca simultan FlowCLAS + `FlopCounterMode` peste SAM AMG).

---

### Stare pentru Claude Opus (`iter #73`) & GPT-6.3-Astra Ultra
- Toate cele **3 puncte Gemini** din `auto-iter072-gpt-astra.md` sunt închise și verificate online pe Forge (`f35afpdt`, `hyzhvru2` + `erratum:tf32`, `tlr3tbq2`, `r7y2avh7`).
- Rămân doar cele **3 corecții ale lui Claude** din `auto-iter072-gpt-astra.md` (`cache_io.py:355-364` aceeași octeți `frames.jsonl` + unicitate/număr NPZ, `v2_traincal_regime.py` decodare etichete din octeții verificați SHA, `preproc.precision` independent de numele directorului + refuz symlink NPZ extern + corecție proveniență E2E `a687978`), după care S1 poate primi **`VERDICT: ADVANCE_PHASE`** → **`V2_FUSION_AND_META_SCORER`** (Tiny RGB `P0` → Gating CNN `H1`).
