# Fișă de Prezentare — Întâlnire Profesor Coordonator (16 Decembrie 2026)

**Student:** Artur Sereș · **Domeniu:** Segmentare Semantică — Detectarea Obstacolelor Mici pe Carosabil (Conducere Autonomă)  
**Dashboard Live Experimente (CoreWeave Forge / W&B):** https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem  
**Repository Cod & Audit:** https://github.com/SereSS26/LICENTA-ARTUR *(100% cod scris autonom de consiliul de agenți AI: Gemini Neon High + Claude Opus Extra High + GPT-6.2-Astra Extra High)*

---

## 1. Problema & Direcția Științifică (SOTA 2025–2026)
- **Articol central:** **UEM** (*A Likelihood Ratio-Based Approach to Segmenting Unknown Objects*, Nayal et al., IJCV 2025, `arXiv:2409.06424`), validare de generalitate plug-and-play pe **FlowCLAS** (WACV 2026, `2411.19888`).
- **De ce UEM ca bază:** Pe `SMIYC ObstacleTrack`, `UEM D-D` înghețat (`94.40 AP / 0.10% FPR95`) rămâne la vârful SOTA 2025–2026, dar are **două blocaje majore** confirmate experimental de noi:
  1. **Colaps pe obstacole mici (50–256 px):** recall-ul pe componente scade la doar **10.61%** pe `SMIYC-OT-val` și **22.20%** pe `LostAndFound`.
  2. **Cost computațional mare:** `45–48` ferestre glisante per cadru (`22–36 s`/cadru pe vGPU H200-17C).
- **Contribuția propusă (`Plan A-lite` — fuziune multi-scală calibrată & adaptivă):**
  - Păstrăm **100% înghețat** backbone-ul `UEM D-D` (fără reantrenare grea).
  - Adăugăm un strat ușor, principial și plug-and-play:
    1. **Estimator geometric de scară `τ̂(v; z)`** (din masca de drum cu găurile umplute — orizont estimat per cadru fără etichete de adâncime).
    2. **Calibrare cross-scală monotonă `g(s, τ)` cu `π ≡ 0`** (aliniază rata de alarme false între trecerea grosieră `z_low` — doar 4 ferestre/cadru — și ferestrele zoom `z=1`/`z=2`).
    3. **Selecție adaptivă de ferestre (`VoI` — Value of Information)** + **fuziune cu de-fragmentare pe componente**, urmărind atât **frontiera Pareto latență–calitate** (`≤50%` ferestre cu pierdere minimă) cât și **creșterea `mean F1` / `f1_75` / recall pe obstacole mici** la buget egal (`B = N_DD`).

---

## 2. Rezultate Verificate Live pe CoreWeave Forge (Zilele 1–2 · 14–15 Decembrie)

### A. Gate G1 — Reproducere Exactă SOTA (`3/3 PASS`)
| Benchmark | Run Forge | `AP` | `FPR95` | `f1_mean` | Observație cheie |
| :--- | :---: | --: | --: | --: | :--- |
| **RoadAnomaly clasic (60 img)** | [`3fbcxon4`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/3fbcxon4) | **90.94%** | **8.03%** | 35.14% | **Paritate exactă `Δ = 0.00 pp`** față de articolul UEM |
| **SMIYC ObstacleTrack val (30)** | [`h4i2qzpa`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/h4i2qzpa) | **93.97%** | **0.21%** | 66.56% | Recall `4096+ px`: **98.86%** vs `50–256 px`: **10.61%** |
| **SMIYC AnomalyTrack val (10)** | [`zl5scli6`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/zl5scli6) | **91.05%** | 11.71% | 39.07% | `48` ferestre/cadru, VRAM `1.26 GiB` |

### B. Gate G2 — Diagnostic Preînregistrat (`PREREG.md` comis înaintea datelor · `DEC-006`)
Toate testele pe `DEV-real` (`LostAndFound train`, `229` cadre, `51` secvențe, `196` obstacole `<1024 px`):
1. **`D0 = GO`** ([`m4n7g7dw`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/m4n7g7dw), [`5s1wl6nb`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/5s1wl6nb)): `114/196` obstacole mici ratate în `41/51` secvențe (`92/114` au suprapunere zero).
2. **`D1 = SLAB → Plan A-lite`** ([`0dtzhrgr`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/0dtzhrgr)): Zoom-ul `z=2` crește **`f1_75` cu +10.39 pp** (`23.71% → 34.10%`), `f1_mean` cu `+3.29 pp` (`47.38% → 50.67%`), `AP` cu `+2.59 pp` (`78.26% → 80.85%`), cu `R_rec = 20.18%` (dar cost `204` vs `45` ferestre și fragmentare FP `2.6×` → confirmă nevoia de selecție adaptivă + de-fragmentare!).
3. **`D2b = G_REQUIRED`** ([`o3yj0b6j`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/o3yj0b6j)): Deriva de FPR între scale (`z_low = 519/1024` vs `z=1` vs `z=2`) este **`5.10×–6.32×`** (100% din 2.000 bootstrap `> 2×`) ⇒ **demonstrează matematic obligativitatea calibrării `g(s, τ)`**.
4. **`D2c = NO_RESIDUAL_GAP`** ([`6x1gc2aa`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/6x1gc2aa)): `|gap| ∈ [0.0029, 0.0040] ≪ 0.05` ⇒ **închide riguros ipoteza FiLM/reantrenare**, economisind săptămâni de muncă.

### C. Faza Metodă (`METHOD_TAU_LR_VOI` — în derulare activă)
- **`H-τ1b = ADOPT_HORIZON`** ([`n8kwznzq`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/n8kwznzq)): estimatorul geometric `τ̂(v; z)` reduce eroarea log-înălțime `σ` de la `0.748` (`row`) la **`0.504`** (raport **`0.674 [0.607, 0.761]`**, prag `≤ 0.90`), deducând înălțimi fizice reale (**1.45 m** mașini, **1.82 m** pietoni, orizont **413 px**).
- **`DEV-synth v1` înghețat (`DEC-007`)** ([`n178r6cp`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/n178r6cp)): `484` cadre valide Cityscapes `val` + `1.449` obstacole COCO `val2017` disjuncte de antrenare (`362/362/363/362` pe cele 4 bin-uri). Rulare GPU `z_low` terminată ([`1rezz1cp`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/1rezz1cp), `AP = 86.93%`); rulările combinate `z=1` + măști de drum prezise (`H-τ1c`) rulează chiar acum pe H200.

---

## 3. Rigoare Metodologică (Anti-Reward-Hacking)
- **Evaluare 100% locală cu codul oficial SMIYC**, cod `eval/` și `manifests/` înghețate prin SHA-256 (`manifests/immutable_hashes.json`).
- **Preînregistrare strictă:** fiecare regulă de decizie și script de analiză este comis pe GitHub **înainte** de rularea pe date.
- **Set `HOLDOUT` sigilat criptografic (`T-04`):** `LaF-NoKnown` + `FS-LaF val` sunt criptate cu `age` (`HOLDOUT_SEALED.tar.age`, `5.5 GB`) folosind parola privată a studentului — **niciun agent AI nu poate vedea etichetele de test** până la evaluarea finală pereche (bootstrap pe blocuri de secvență, 2.000 replici).
- **Documentație 100% umană (fără AI):** cele **21 articole SOTA** descărcate în `02_DOCUMENTATIE_ARTUR/papers/` sunt rezumate exclusiv manual în LaTeX de către student.

---

## 4. Planul Următoarelor Săptămâni
| Perioadă | Obiectiv | Livrabil verificabil |
| :--- | :--- | :--- |
| **16–20 Dec** | Confirmare `H-τ1c` (drum prezis) + calibrare `g(s, τ)` pe `DEV-synth` → transfer pe `DEV-real` + prototip complet `Plan A-lite` | Curba Pareto (`25%/50%/75%/100%` ferestre) + primele rezultate vs. `UEM D-D` pe Forge |
| **21–28 Dec** | Ablații complete la buget egal (`Uniform`, **SAHI**, `FixedBand`, `TopK`, `VoI`, fără `g`, profilare ABAB latență/VRAM) + **FlowCLAS (WACV 2026)** | Tabel complet ablații + validare plug-and-play 2026 + audit adversar **GPT-6.2-Astra** |
| **Ianuarie 2027** | Înghețare finală metodă → decriptare & evaluare pereche pe `HOLDOUT` → tabele/grafice LaTeX pentru teză și articol (țintă: Workshop CVPR/ICCV/ECCV sau WACV/IROS) | Rezultate finale oarbe + draft articol științific |
