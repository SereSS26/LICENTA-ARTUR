# PREREG.md — Preînregistrarea Oficială a Experimentelor (Gate G2 → Final)

- **Proprietar (`AGENTS.md` §2):** Gemini Neon High (Antigravity)
- **Data ratificării:** 2026-12-14 (înainte de rularea oricărui shard de date D1 pe `DEV-real`)
- **Decizie asociată:** `DEC-005` (`coord/DECISIONS.md`)
- **Articol central & model ancoră înghețat:** `UEM D-D` (`arXiv:2409.06424`, commit `1d76b9d`, `d_d.ckpt` sha256 `a50fb82f2207214b3aabb17cc828c2223d851fccbc649adaa49ce747ae04f76d`, `dinov2_vitb14_reg4` pin `85a24602`, `eval/` tree sha256 `cf71407d067288deab59bb83978dc11c80533d6de92067574b1b230327fea5ea`).
- **Principiu științific unic:** `τ-LR + VoI` (*Scale-Calibrated Value-of-Information Resolution Allocation* peste `UEM D-D` înghețat, cu validare de generalitate 2026 pe `FlowCLAS` WACV 2026).

---

## §0. Izolarea Split-urilor și Limite de Acces (Anti-Overfitting)
| Split | Manifest / Conținut | Regulă de acces |
| :--- | :--- | :--- |
| **`G1-PARITY`** | `manifests/road_anomaly_60.json` (60 img) | **ÎNCHEIAT & PASS (`90.94% AP / 8.03% FPR95`, `Δ = 0.00 pp`, Forge `3fbcxon4`)** |
| **`TRAIN`** | `UEM D-D` înghețat + Cityscapes train (`/home/ai/Downloads/archive(1,2).zip`) + lipiri COCO | Singurul loc unde se potrivesc cei ~7 parametri (`g`, `σ`) |
| **`DEV-synth`** | Cityscapes val + lipiri COCO disjuncte de `TRAIN` | Iterații nelimitate |
| **`DEV-real`** | `manifests/laf_train_g2_stride5_229.json` (229 cadre / 51 secvențe, 196 componente `<1024 px`) & `laf_train_valid_1030.json` | **Strict evaluare — 0 parametri potriviți pe el!** Max **20 configurații** (`n_configs`), declarat transparent în articol |
| **`SELECT`** | `manifests/smiyc_ot_val_30.json` (30 img, baseline Forge `h4i2qzpa`) + `smiyc_at_val_10.json` (10 img, `zl5scli6`) | Max **5 decizii**, fiecare logată în `coord/DECISIONS.md` |
| **`HOLDOUT`** | `LaF-NoKnown` + `FS-LaF val` (sigilate în `data/holdout_pending_encrypt/`, criptate `age` de Artur — `T-04`) | **Strict inaccesibil agenților.** O singură deschidere finală pereche (baseline vs. candidat înghețat) + 1 rezervă de urgență logată |

---

## §D0. Ratificare Putere Statistică (GO)
- **Run D0 de referință:** Forge [`m4n7g7dw`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/m4n7g7dw), `results/g2/G2-D0-laf-stride5.json` (`sha256=9d6cfbf46ffb13a486f2ea2b4bb404b00300934f43a4e994813cf9bfb82d21d4`), audit `results/g2/G2-D0-audit.json` (`sha256=e26e54bc1c657118de799ce1ead66747fee537664bf5474ae44d32a68203178e`).
- **Populația oficială D0 pe `LaF-train-G2-stride5-229` (componente GT de 50–1024 px):**
  - Total componente mici: **`196`** (`95` în `50–256 px`, `101` în `256–1024 px`) în **`46` secvențe** (cele 16 componente `<50 px` sunt excluse, evaluatorul OT elimină componente prezise `<50 px`).
  - Ratări baseline (`M`, `sIoU_gt < 0.5` la `t* = -4.507985884464753`): **`M = 114`** (**≥ 40 în ≥ 10 secvențe → VERDICT D0 = GO**).
  - Detecții baseline (`H`, `sIoU_gt ≥ 0.5` la `t*`): **`H = 82`** (`DR_small = 41.84%`).
  - `fp_sum0 = 1496` (suma întreagă pe toate 11 pragurile sIoU și 229 cadre), `fp0 = 1496 / (11 * 229) = 0.5938864628820961` FP/cadru.

---

## §D1. Protocol Preînregistrat — Oracle-Resolution (v3, cod fixat înainte de date)
1. **Implementare de referință înghețată:** `src/roadobs/d1_analysis.py` la commit `3cba252` (`sha256=d0d8b8cc3575b42ad70ead9608d20b2ed2d70c01cf25597f9e4c1dbc4c0011b1`) și `scripts/g2_d1_oracle_resolution.py` (`sha256=17d90813b78003e56d3c641da10b2710dff573c7845b0aa3e539fa234ed2f541`), self-test 31/31 PASS (Forge `0cw3dt0l`). Orice modificare ulterioară necesită amendament explicit în `DECISIONS.md`.
2. **Grila de praguri:** `G = {-12.00, -11.75, …, +4.00}` (65 praguri) ∪ `{t*}` = 66 praguri per cadru, stocate compact fără hărți FP32 pe disc.
3. **Pragul echivalent de alarme false `t_eq(z)` (exact pe sume întregi):**
   - `t_eq(z) = min{t ∈ G : Σ_f Σ_k fp_k(z, t') ≤ 1496 pentru orice t' ∈ G cu t' ≥ t}`.
   - Dacă nici `+4.00` nu respectă condiția, rularea e marcată infezabilă și `R_rec(z) := 0` (conservator).
4. **Asimetria declarată:** comparația primară e baseline la `t*` vs. zoom la `t_eq(z)` (unde `fp(z, t_eq) ≤ fp0`, conservator pentru zoom).
5. **Bootstrap & Intervale de încredere:** block-bootstrap pereche pe **secvențe** (2000 replici, seed 0, identic cu `eval/smiyc_wrapper.py::paired_block_bootstrap`). IC primar = `fixed` (prag fixat pe rularea completă); se raportează suplimentar `reselect` ca analiză de sensibilitate (nu intră în verdict).
6. **Paritate obligatorie `z=1`:** rularea `z=1` pe grilă (1 shard) trebuie să treacă `d0_parity` pe toate cele 229 de cadre față de `G2-D0` (`m4n7g7dw`); la eșec analiza se oprește.
7. **Praguri fixe GO / SLAB / STOP pentru D1:**
   - **GO:** `R_rec(z=2) ≥ 25%` **ȘI** selectorul-oracol la buget `B = N_DD` (45 ferestre/cadru pe LaF) atinge `ΔDR_small ≥ +8 pp` cu limita inferioară a IC95% block-bootstrap `> 0` (un selector infezabil forțează `SLAB` chiar dacă `R_rec ≥ 25%`).
   - **SLAB:** `10% ≤ R_rec(z=2) < 25%` (sau `R_rec ≥ 25%` dar selectorul-oracol ratează `Δ ≥ +8 pp` / IC95% > 0).
   - **STOP:** `R_rec(z=2) < 10%`.
8. **Ordinea și bugetele shard-urilor GPU:**
   - `z = 2`: 4× `P1` (`--timeout-min 165`, `plan_sha256=f71bd5b1…`)
   - `z = 1`: 1× `P1` (`--timeout-min 170`, `plan_sha256=5188fb3b…`)
   - Selector-oracol (varianta B: 4 ferestre grosiere + `K=41` ferestre fine, buget total `45 = N_DD`)
   - `z = 1.5`: 3× `P1` (`--timeout-min 135`, `plan_sha256=b5c07924…`)

---

## §D2. Protocol Preînregistrat — Oracle-Scale-Shift & Drift între Scări
- **D2a (Deriva pragului cu scara `τ`):** GO dacă calibrarea izotonică/monotonă pe binuri de `τ` câștigă `≥ +2 pp mean F1` sau `≥ +5 pp recall` pe obiecte mici (sau reduce log-loss pe secvențe excluse cu `≥ 5%` relativ, IC95% > 0) și păstrează `≥ 50%` din câștig din `DEV-synth` pe `DEV-real`.
- **D2b (Drift FPR între scări `z ∈ {0.5, 1, 2}`):** raportul FPR pe pixelii inlier de drum la prag comun `> 2×` face calibrarea `g(s, τ)` obligatorie; `≤ 1.25×` permite fuziune simplă prin înlocuire.
- **D2c (Ranking rezidual):** gol AUROC `≥ 0.05` între binul cu `τ` minim și cel cu `τ` maxim după zoom `z=2` → candidat pentru Faza B (FiLM), blocat până la G3.

---

## §Decizia G2 (Matrice fixă)
- **Plan A:** `D1 = GO` și (`D2a = GO` sau `D2b > 2×`) → metoda completă **`τ-LR + VoI`** (~7 parametri pe `UEM D-D` înghețat).
- **Plan A′:** `D1 = GO`, fără drift → alocare adaptivă de rezoluție `VoI` cu fuziune simplă.
- **Plan A-lite (Eficiență):** `D1 = SLAB` → bandă fixă + `g` sau `1×` selectiv cu `≤50%` ferestre, `p95 ≤ 75%` baseline, pierdere `≤ 1 pp`.
- **Plan C:** `D1 = STOP` și `D2a = GO` → articol despre calibrarea LR condiționată de scară.
- **Plan D:** `D1 = STOP` și `D2a = STOP` → articol diagnostic stratificat pe scară (*„Where do Likelihood-Ratio Road Obstacle Detectors Fail?”*).

---

## §Endpoint-uri Finale și Ablații Obligatorii
- **Endpoint primar:** `Δ mean F1` pe componente (cod oficial SMIYC) + **co-primar de mecanism** `Δ recall` pe binurile `50–256` și `256–1024 px` la `FP/cadru` fixat pe `DEV` și buget de latență `p50 ≤ 1.05×` baseline (`ABAB` sincronizat pe 200 cadre).
- **Non-inferioritate:** `AUPR` nu scade cu `> 1.0 pp`, `FP/cadru` nu crește cu `> 0.1`.
- **Ablații obligatorii la buget egal:** `UEM D-D` oficial, trecere globală simplă, ferestre uniforme, **SAHI**, bandă fixă `τ < τ0`, top-K după incertitudine, **VoI analitic**, VoI învățat (`d̂_jz`), selector-oracol, zoom exhaustiv `z=2`, fuziune fără `g`, `π` învățat, plus validare plug-and-play pe **FlowCLAS (WACV 2026)**.
