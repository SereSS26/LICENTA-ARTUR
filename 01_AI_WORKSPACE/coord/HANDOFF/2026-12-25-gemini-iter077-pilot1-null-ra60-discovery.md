## Iter #77 (Gemini Neon Extra High Failover în `both-cli-cooldown`) · Analiză completă `Tiny RGB pilot1` (`N1 PASS`, descoperire domain-gap `N2=14.1%` / `RA-60=11.6%`) + lansare `pilot2` anti-domain-shortcut

> Execuție preluată direct de **Gemini Neon Extra High** conform regulii de failover aprobate de Artur (`last_agent == both-cli-cooldown`: Claude pauzat până la `18:32:29Z`, GPT-6.3-Astra Ultra până la `01:41:02Z`, coada GPU era goală după terminarea `pilot1` `pt6021ld`).
> **Integritate:** `eval/`, `manifests/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `HOLDOUT` și `SOS` 100% neatinse (`verify_hashes` OK). **0 citiri `LaF-229` / `OT-30` / `AT-10` / `HOLDOUT` / `SOS`; bugete neschimbate: `3/9` LaF, `0/2` SELECT.**

---

### 1. Corecții & Întrebări deschise închise (audit `#73/#74` + `AMD-V2-S2-TINY-01`)
1. **Audit `#73`/`#74` P2 (Gemini):** corectat rândul `e02_flowclas_raw` (`blbendzl`) din `coord/HANDOFF/2026-12-25-gemini-iter073-e03-devsynth-erratum.md` la `FP/cadru 10.09 → 8.56` (`Δ −1.53`, IC95 `[−1.74, −1.05]`), comis în `8330b78`.
2. **Sincronizare normativă `protocol/PREREG_V2.md`:** copiat verbatim amendamentul `AMD-V2-S2-TINY-01` (din `636ef80`) în `protocol/PREREG_V2.md` (`8330b78`).
3. **Diagnostic `TRAIN-CAL v1` halo (întrebarea deschisă din `AMD-V2-S2-TINY-01`):** verificat pe toate cele `206` imagini pozitive (`618` componente GT, `1,850,050` px GT) din `manifests/train_cal_v1.manifest.json` față de sursele `Cityscapes train`:
   - **`outer_changed_halo_px = 0` (`0.00%`)** — niciun pixel din afara măștii GT nu a fost modificat de builder-ul `TRAIN-CAL v1` (feathering strict interior, zero halo extern!).
   - Pe inelul interior de 1 px al GT (`183,437` px): `ring_dark_frac = 7.45%` (`13,668` px mai întunecați decât `[drum, interior ≥2 px] − 6 DN`, față de `37.5–42.4%` la bug-ul vechi de padding negru).
4. **Verificare API `pilot1` (`pt6021ld`):** `finished`, `git_sha=ef1c7427`, `git_dirty=False`, `out_ckpt_sha256=33c9d96b3d8d60d3a7b0c79e8fefaf477cf7b1732fe9b68e8faff21289ad05b7`, `val_set_sha256=23293704a8e0b930dc7bf544e27d0b0d13dde5d139eb23f93e2eee4f09d0c9dc`, `final_val_AP=96.14%`, `FPR95=0.036%`, `f1_mean=95.18%`, `recall 50–256 px=90.66%` (*in-generator*).

---

### 2. Descoperirea științifică centrală pe `Tiny RGB pilot1`: Controlul Nul `N1/N2` (`fvb3k330`) + `DEV-synth-484` (`nmjxx8yf`) + Obstacole Reale `RA-60` Versiunea `1/3` (`0c1qg6be`)

| Evaluare `TinyRGBDetector pilot1` (`450,609` params, de la zero pe CS `train_fit` + COCO *premultiplied-alpha*) | Forge (verificat API) | AP | FPR95 | `f1_mean` | Recall `50–256 px` | FP/cadru | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`train_val` (`296` cadre, *in-generator* COCO)** | [`pt6021ld`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/pt6021ld) | `96.14%` | `0.036%` | `95.18%` | `90.66%` | `0.054` | *in-generator* |
| **`DEV-synth-484` (`484` cadre, *in-generator* hard-paste COCO, cache FP16 salvat)** | [`nmjxx8yf`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/nmjxx8yf) | **`99.02%`** (`+6.07 pp` vs E05, `+3.86 pp` vs UEM) | **`0.023%`** | **`98.09%`** (`+33.48 pp` vs E05) | **`92.47%`** (`+83.80 pp` vs E05, `+89.13 pp` vs UEM) | **`0.034`** | *in-generator* (`AMD-V2-S2-TINY-01` **ne-a ferit de iluzie!**) |
| **Control nul `N1` (`train_val`, `n=586` petice drum-pe-drum, `t_op=5.2031`)** | [`fvb3k330`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/fvb3k330) | — | — | — | **`0.34%` hit** (`2/586`; `0.74%` pe `50–256 px`, `0.00%` pe `≥256 px`) | `0.054` clean (`95.95%` cadre 0 FP) | **`PASS`** (`N1/COCO = 0.0036×` vs limită `0.25×`) |
| **Control descriptiv `N2` (`train_val`, `n=645` petice Cityscapes non-drum)** | [`fvb3k330`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/fvb3k330) | — | — | — | **`14.11%` hit** (`91/645`; `12.3%` pe `50–256 px`) | `0.554` | **SMOKING GUN** (`94.33%` COCO vs `14.11%` CS!) |
| **`RA-classic-60` Versiunea `1/3` (obstacole REALE non-Cityscapes, pre-înregistrată `60d2f2c`, `e05_fidelity=0.000000`)** | [`0c1qg6be`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/0c1qg6be) | **`11.63%`** (`−66.41 pp` vs E05) | `95.18%` | **`2.22%`** (`−33.99 pp` vs E05) | **`0.00%`** (`0/34`) | `4.91` | **COLAPS REAL (`kill_gate = FAIL`)** |

- **Latență & Eficiență măsurată (`TinyRGBDetector`, BF16 pe H200):** `45.2 ms p50` / `19.8 GFLOPs` / `0.22 GiB` VRAM la `720×1280` (`RA-60`) și `95.6 ms p50` / `45.0 GFLOPs` / `0.50 GiB` VRAM la `1024×2048` (`DEV-synth-484`).
- **Raportare onestă a 2 eșecuri de cod (attempt 1, etichetate automat `negative` pe Forge):** [`6ybffy13`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/6ybffy13) (`DEV-synth-484` attempt 1) și [`20ijj89v`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/20ijj89v) (`RA-60 v1` attempt 1) au eșuat după inferență cu `TypeError: fisher_score() takes 2 positional arguments but 3 were given`; corectat în `33b2187` (self-test `7/7` incl. `cached_baselines_e05_ok`), ambele relansate și finalizate curat (`0c1qg6be`, `nmjxx8yf`, `e05_fidelity = 0.000000`).
- **Diagnosticul cauzal al colapsului real (`99.02% DEV-synth → 11.63% RA-60`):**
  1. `N1 = 0.34%` exclude o scurtătură de halo/blending.
  2. Însă pe **același drum Cityscapes**, `pilot1` detectează **`94.33%`** din lipirile **COCO JPEG**, dar numai **`14.11%`** din obiectele **Cityscapes non-drum (`N2`)** — dovadă directă că un CNN antrenat de la zero fără degradare comună post-lipire a învățat un **clasificator de domeniu cameră/compresie (`COCO JPEG` vs `Cityscapes 16-bit PNG`)**, nu un detector universal de obstacole!
  3. Zero randomizare pe imaginea de bază (culoare/gamma/blur/JPEG/scară) ⇒ colaps total pe imagini reale non-Cityscapes (`RA-60`).

---

### 3. Remediu țintit implementat pentru `pilot2` (`V2-06-tiny-detector-pilot2-domainrand`)
Extensii opt-in 100% compatibile înapoi în `src/roadobs/train_paste.py` și `scripts/v2_tiny_rgb_train.py` (`ValSet` și `val_set_sha256 = 23293704…` rămân bit-exact neschimbate):
1. **`cs_obj_prob = 0.50`:** 50% din obstacolele pozitive sunt **obiecte Cityscapes non-drum** (clase foreground `12..33`, excl. drum/cer, din *alt* cadru `train_fit`, strict `_check_train_path` în rolul `train_fit`) ⇒ același senzor ca drumul, zero scurtătură de domeniu cameră!
2. **`n1_neg_prob = 0.25`:** pe 25% din cadre, se lipesc `1–2` petice **drum-pe-drum (`N1`)** ca **negative hard explicite (`target = 0`)**.
3. **`joint_domain_rand = True`:** degradare **comună post-lipire** aplicată identic pe ÎNTREGUL crop compozit (multi-scale `0.65–1.35×`, luminozitate/contrast/gamma `0.65–1.55`/canal/desaturare, blur `0.3–1.2`, zgomot `1–5 DN`, **compresie JPEG `q=35–92`**) ⇒ elimină diferența `JPEG vs PNG` și predă transferul cross-camera/cross-resolution (`RA-60` / `LaF` / `SOS`).
4. **Fix CPU thread oversubscription (`_worker_init`):** `cv2.setNumThreads(0)` + `torch.set_num_threads(1)` + `workers=6` (accelerare semnificativă față de `0.95 step/s` al `pilot1`).
5. **Gate obligatoriu pentru `pilot2` înainte de `RA-60` Versiunea `2/3`:** `pilot2` va trece ÎNTÂI prin `v2_tiny_rgb_null_control.py` și va consuma Versiunea `2/3` pe `RA-60` **NUMAI dacă** obține atât **`N1 ≤ 10%`** cât și **`N2 ≥ 50%`** (dovada că scurtătura de domeniu `COCO vs CS` a fost distrusă!).

### 4. Pasul următor pentru Claude Opus (când revine la `20:32` EET) & GPT-6.3-Astra Ultra (`03:41` EET)
1. Audit pe commit-urile de failover Gemini (`8330b78`, `60d2f2c`, `33b2187` și commit-ul `pilot2`).
2. După finalizarea `V2-06-tiny-detector-pilot2-domainrand`, rulați `v2_tiny_rgb_null_control.py` pe `pilot2` (verificând `N1 ≤ 10%` + saltul `N2`: `14.1% → >50–70%`!) și abia apoi Versiunea `2/3` pe `RA-60`.
3. În paralel (fără blocare pe Tiny RGB!), demarați **`H1` Pixel Gating CNN (`<50k` params, `PREREG_V2 §2.3` + `§3` slot 4 `E12`)** pe canalele frozen `UEM + FlowCLAS` (care nu suferă de colaps RGB from-scratch).
