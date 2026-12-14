# Plan Final de Consens — Consiliul celor 3 Agenți (`Gemini` + `Claude Opus xhigh` + `GPT-6.2-Astra xhigh`)

> [!IMPORTANT]
> **Rezultatul real al dezbaterii în 2 runde (Runda 1 critică independentă + Runda 2 dezbatere încrucișată):**
> Toți cei 3 agenți au **respins unanim** planul inițial cu „3 piloni / 3 modele fundaționale lipite” (DINOv3 + Depth Anything V2 + SAM 2), au prins **2 erori de ID arXiv** în lista inițială, au auditat live profilul real al GPU-ului (`NVIDIA H200-17C` = **vGPU cu ~14.5 GiB liberi**, nu H200 întreg) și au convergit pe o **contribuție științifică unificată, matematic riguroasă, realizabilă în 60 de zile și defensabilă în fața recenzorilor CVPR/ICCV/IROS**.

---

## 1. De ce am schimbat radical planul inițial (4 descoperiri critice ale consiliului)

1. **`FPR95` la nivel de pixel este deja saturat pe `RoadObstacle21`:** `UEM D-D` raportează deja **94.40 AP și 0.10% FPR95** folosind deja inferență cu **ferestre glisante `518×1036`**. Spațiul real de progres SOTA nu este la `FPR95` (unde maximul teoretic de câștig e 0.10 pp!), ci la **`mean F1` pe componente (~67.2%)** și la **recuperarea obstacolelor foarte mici (*tiny*) sub buget fix de latență**.
2. **Pilonii inițiali aveau defecte de noutate și metodologie:**
   * *SAM 2 prompting* este deja publicat de **S2M** (CVPR 2024), **UGainS** (GCPR 2023), **DetSeg** (ICCV 2025), **Shoeb et al.** (VISAPP 2025 — chiar autorii UEM!) și **SAFe** (2026 — unde SAM3 chiar strică `FPR95` pe FS-L&F de la 2.5 la 11.0!).
   * *Adâncimea monoculară per pixel* (Depth Anything V2) are raport semnal-zgomot ≈ 1 exact pe obstacolele mici la distanță, ratează obstacolele plate legitime (scânduri, cartoane) și adaugă al doilea encoder RGB supus acelorași umbre.
   * *Intersecția strictă cu masca de drum* decupează chiar obstacolul (care apare ca gaură în masca `road`), iar folosirea ROI-ului oficial SMIYC la inferență ar fi **scurgere de informație privilegiată**.
3. **Constrângeri reale descoperite live pe `server-cp05`:**
   * GPU-ul este **`NVIDIA vGPU for Compute`** (`17,408 MiB` total, dar ~`2,586 MiB` sunt ocupați de 4 instanțe `gnome-remote-desktop-daemon`) → **buget sigur real: ≤ 14.0 GiB VRAM**. Latența se raportează **relativ față de baseline pe același vGPU** (intercalat ABAB, p50/p95) + **GFLOPs** + **ferestre/cadru**.
   * Discul are `245 GB` liberi → salvarea hărților FP32 la 50 de rulări ar umple discul (>400 GB). În dezvoltare salvăm doar statistici per imagine/componentă; hărți FP16 comprimate doar la evaluările finale.
4. **Țintă de publicare realistă:** workshop internațional de top (**CVPR / ICCV / ECCV Workshops — SAIAD / VAND / 2COOOL**) sau conferință de robotică/vehicule autonome (**IROS / IV / ICRA**), cu șansă solidă de acceptare datorită rigorii experimentale și ablațiilor corecte.

---

## 2. Articolul Central și Principiul Științific Unic

### ⭐ Articolul Central (Consens 3/3)
* **UEM** — Nayal, Shoeb & Güney, *A Likelihood Ratio-Based Approach to Segmenting Unknown Objects* ([arXiv:2409.06424](https://arxiv.org/abs/2409.06424), IJCV 2025, cod oficial: [NazirNayal8/UEM-likelihood-ratio](https://github.com/NazirNayal8/UEM-likelihood-ratio)).
* **Configurația ancoră înghețată:** `UEM D-D` (DINOv2 ViT-B/14 + Mask2Former + UEM, **înghețat**).
* **Fallback imediat (dacă UEM nu trece Gate G1 până în Ziua 10):** **RbA** ([arXiv:2211.14293](https://arxiv.org/abs/2211.14293), Swin-B), aplicând exact același principiu.

### Contribuția Unificată: **Scale-Calibrated Value-of-Information Resolution Allocation (`τ-LR + VoI`)**

În loc să lipim 3 modele mari, păstrăm **o singură rețea UEM înghețată** (adăugând doar **~7 parametri învățați**) și **redistribuim același buget de calcul al baseline-ului** ($B = N_{\text{DD}}$ treceri `518×1036` pe cadru) după perspectivă:
* **Rezoluție mai grosieră ($z < 1$)** în prim-plan, unde un obstacol acoperă deja zeci de tokeni ViT;
* **Zoom selectiv peste nativ ($z \in \{1.5\times, 2\times\}$)** pe regiunile îndepărtate / incerte unde obstacolele mici (10–30 px) ocupă sub 1 token (14 px), extrăgând crop-ul direct din imaginea originală (de ex. `259×518` interpolat la `518×1036` pentru $z = 2$).

#### Variabila unică observabilă (fără nicio rețea de adâncime în plus):
Amprenta așteptată în tokeni la rândul $v$ și zoom-ul $z$:

$$\tau(v; z) = z \cdot h_{\text{ref}} \cdot \frac{\kappa(v)}{14}, \qquad \kappa(v) \propto W_{\text{px}}(v)$$

unde lățimea carosabilului $W_{\text{px}}(v)$ se obține printr-o regresie liniară simplă pe rânduri din masca de drum prezisă (cu găurile umplute: `fill_holes(close(road))`). **Aceeași variabilă $\tau$ guvernează simultan două componente legate matematic:**

1. **Decizia — Calibrare Likelihood Ratio condiționată de scară $g(s, \tau)$ (5 parametri monotoni):**
   $$g(s, \tau) = e^{\alpha_0 + \alpha_1 \log \tau}\,s + \beta_0 + \beta_1 \log \tau + \beta_2 \log^2 \tau$$
   * Antrenată prin regresie logistică pe `TRAIN` (Cityscapes + lipiri COCO cu clase echilibrate în fiecare bin de $\tau$, astfel încât priorul de poziție $\pi(\tau) \equiv 0$ — **nu poate trișa învățând doar „orizontul”**).
   * Rezolvă problema critică de **drift între scări**: scorurile grosiere $s_c$ ($z<1$) și cele zoomate $s_f$ ($z>1$) devin comparabile pe aceeași scară de raport de verosimilitate înainte de fuziune (înlocuire în zona centrală disjunctă a ferestrei + blending liniar pe margini).
2. **Calculul — Selector de ferestre după Valoarea Informației (VoI, ~2 parametri):**
   $$u_j = \sum_{i \in j} w_i \,\Phi\!\left(-\frac{|g(s_{c,i}, \tau_{c,i}) - t|}{\sigma(\tau_{c,i})}\right), \qquad w_i \propto \tau_i^{-2}, \qquad \sigma(\tau) = e^{\gamma_0 + \gamma_1 \log \tau}$$
   * Alege top-$K$ ferestre ($1 + K \le B$) unde zoom-ul are cea mai mare probabilitate să schimbe decizia asupra unui obstacol mic.
   * Testat obligatoriu împotriva unui set strict de controale la **buget identic**: `UEM D-D` oficial, trecere globală simplă, ferestre uniforme, **SAHI** la FLOPs egale, bandă fixă de perspectivă ($\tau < \tau_0$), top-$K$ după incertitudine, selectorul învățat de utilitate marginală $\hat{d}_{jz}$, fuziune fără $g$, și **selector-oracol**.
   * *Regula de onestitate:* dacă banda fixă intră în intervalul de încredere al VoI (≤1 pp), păstrăm varianta simplă și formulăm corect revendicarea.
3. **Faza B (opțională, blocată până la Gate G2/G3):** Condiționarea **FiLM** a capetelor UEM pe $\tau$ se deblochează **doar** dacă G2 arată un gol de ranking $\ge 0.05$ AUROC care persistă și după zoom $z=2$, dacă un pilot de ≤24h GPU aduce $\ge +1$ pp `mean F1` peste varianta înghețată, și dacă mai sunt ≥35 zile.

---

## 3. Lista Finală și 100% Verificată a celor 20 de Articole SOTA (pentru documentația scrisă manual)

> [!TIP]
> **Toate cele 20 de ID-uri de mai jos au fost verificate live (0 erori, 0 halucinații).** Citește **articolele 1–14 în primele 10–14 zile** (în special **#8–#14**, care fixează noutatea față de concurenții direcți înainte de `PREREG.md`), iar **#15–#20** în Săptămâna 3.

| Nr. | Articol | Rol în documentație | Identificator verificat |
| :-: | :--- | :--- | :--- |
| 1 | **Lost and Found** — Pinggera et al. (IROS 2016) | Problema obstacolelor mici & secvențe stereo | [arXiv:1609.04653](https://arxiv.org/abs/1609.04653) |
| 2 | **Fishyscapes** — Blum et al. (IJCV 2021) | Puncte oarbe în segmentare & protocol `FS-LaF` | [arXiv:1904.03215](https://arxiv.org/abs/1904.03215) |
| 3 | **SegmentMeIfYouCan (SMIYC)** — Chan et al. (NeurIPS D&B 2021) | Benchmark-ul primar (`OT`/`AT`) & metrici pe componente | [arXiv:2104.14812](https://arxiv.org/abs/2104.14812) |
| 4 | **Outlier Exposure** — Hendrycks et al. (ICLR 2019) | Fundamentul antrenării cu date auxiliare negative | [arXiv:1812.04606](https://arxiv.org/abs/1812.04606) |
| 5 | **Likelihood Ratios for OOD Detection** — Ren et al. (NeurIPS 2019) | Fundamentul teoretic al raportului de verosimilitate | [arXiv:1906.02845](https://arxiv.org/abs/1906.02845) |
| 6 | **Mask2Former** — Cheng et al. (CVPR 2022) | Arhitectura *mask transformer* de bază | [arXiv:2112.01527](https://arxiv.org/abs/2112.01527) |
| 7 | **DINOv2** — Oquab et al. (2023) | Backbone-ul self-supervised folosit de UEM | [arXiv:2304.07193](https://arxiv.org/abs/2304.07193) |
| 8 | ⭐ **UEM** — Nayal, Shoeb & Güney (IJCV 2025) | **ARTICOLUL CENTRAL** (ancoră matematică & cod) | [arXiv:2409.06424](https://arxiv.org/abs/2409.06424) |
| 9 | **Shoeb et al.** — *Segment-Level Road Obstacle Detection Using VFM Priors and Likelihood Ratios* (VISAPP 2025) | Concurent direct (extensia autorilor UEM cu SAM) | [arXiv:2412.05707](https://arxiv.org/abs/2412.05707) |
| 10 | **ULRE** — Holle et al., *Uncertainty-Aware Likelihood Ratio Estimation* (ICCVW 2025, 2COOOL) | Concurent matematic direct pe Likelihood Ratio | [arXiv:2508.00587](https://arxiv.org/abs/2508.00587) |
| 11 | **Perspective Aware Road Obstacle Detection** — Lis et al. (RA-L 2023) | Precedent obligatoriu de perspectivă & scalare | [arXiv:2210.01779](https://arxiv.org/abs/2210.01779) |
| 12 | **SAHI** — Akyon et al., *Slicing Aided Hyper Inference* (ICIP 2022) | Baseline obligatoriu de slicing + upscaling pentru obiecte mici | [arXiv:2202.06934](https://arxiv.org/abs/2202.06934) |
| 13 | **MagNet** — Huynh et al., *Progressive Semantic Segmentation* (CVPR 2021) | Precedent de rafinare progresivă multi-scală | [arXiv:2104.03778](https://arxiv.org/abs/2104.03778) |
| 14 | **RbA** — Nayal et al., *Segmenting Unknown Regions Rejected by All* (ICCV 2023) | Primul comparator & fallback oficial la G1 | [arXiv:2211.14293](https://arxiv.org/abs/2211.14293) |
| 15 | **Mask2Anomaly** — Rai et al. (ICCV 2023 Oral) | Comparator clasic mask-level pe `RoadObstacle21` | [arXiv:2307.13316](https://arxiv.org/abs/2307.13316) |
| 16 | **UNO** — Delić et al. (BMVC 2024) | Ensembling uncertainty + *negative objectness* | [arXiv:2402.15374](https://arxiv.org/abs/2402.15374) |
| 17 | **PixOOD** — Vojíř et al. (ECCV 2024) | Comparator rutier bazat pe reprezentări DINOv2 pe patch-uri | [arXiv:2405.19882](https://arxiv.org/abs/2405.19882) |
| 18 | **S2M** — Zhao et al., *Segment Every Out-of-Distribution Object* (CVPR 2024) | Prompting SAM din hărți de anomalie | [arXiv:2311.16516](https://arxiv.org/abs/2311.16516) |
| 19 | **DetSeg** — Zhu et al., *Beyond Pixel Uncertainty: Bounding the OoD Objects in Road Scenes* (ICCV 2025) | Eliminarea alarmelor false la margini (object-level) | [DOI:10.1109/ICCV51701.2025.00793](https://doi.org/10.1109/ICCV51701.2025.00793) |
| 20 | **SAFe** — *Segment-guided Aggregation of Feature Densities* (Preprint, sept. 2026) | Reperul de frontieră 2026 (DINOv3 + flows + SAM3, 7.7 s/img) | [arXiv:2609.24204](https://arxiv.org/abs/2609.24204) |

*(Citări suplimentare importante pentru bibliografia articolului final, dar în afara celor 20 rezumate manual: **SegBlocks** `2011.12025`, **OoDIS** `2406.11835`, **ISSU** `2503.22309`, **RPL** `2211.14512`, **UGainS** `2308.02046`, **Cityscapes** `1604.01685`, **Guo et al.** calibrare `1706.04599`.)*

---

## 4. Protocolul Strict de Split-uri, Metrici și CoreWeave Forge

### Izolarea datelor (Anti-Overfitting)

| Split | Conținut | Regulă de acces |
| :--- | :--- | :--- |
| **G1-PARITY** | **Road Anomaly clasic** (60 imagini publice) | Exclusiv verificare reproducere checkpoint la G1 (`90.94 AP / 8.03 FPR95`), păstrând HOLDOUT 100% neatins! |
| **TRAIN** | `UEM D-D` înghețat + Cityscapes train + lipiri COCO consistente cu perspectiva | Singurul loc unde se potrivesc cei ~7 parametri ($g, \sigma$). |
| **DEV-synth** | Cityscapes val + decupaje COCO disjuncte de TRAIN | Iterații nelimitate ale agenților. |
| **DEV-real** | **LostAndFound train** (51 secvențe, 1036 cadre) | **Doar evaluare** (0 parametri potriviți pe el!), auditat pentru disjuncție de HOLDOUT; max 20 configurații logate (`n_configs`). |
| **SELECT** | `RoadObstacle21 val` (30 img) + `RoadAnomaly21 val` (10 img) | Max 5 decizii, fiecare consemnată în `coord/DECISIONS.md`. |
| **HOLDOUT** | `LaF-NoKnown` + `FS-LaF val` (raportate ca aceeași familie) | **Criptat cu `age` (parola exclusiv la student)**. O singură deschidere finală (comparație pereche baseline vs. candidat) + 1 rezervă de urgență logată. |
| **TEST** | Serverul oficial **SMIYC Codabench** (`OT` primar, `AT` transfer) | **2 trimiteri:** `S1` (Zilele 12–14, baseline `UEM D-D` prin harness-ul nostru) și `S2` (~Ziua 45, candidatul înghețat). |

### Endpoint-uri și Statistică
* **Endpoint primar:** $\Delta \text{mean F1}$ oficial pe componente pe `SMIYC-OT`, la $B = N_{\text{DD}}$ și latență `p50` $\le 1.05\times$ baseline (`ABAB` sincronizat pe 200 cadre după 30 cadre warm-up).
* **Endpoint de mecanism (co-primar):** $\Delta \text{recall}$ pe binurile *tiny* (componente $\ge 50$ px și $< 1024$ px / $<0.1\%$ arie nativă + raportare separată pentru lățime 10–30 px) pe `HOLDOUT`, la rată de `FP/cadru` fixată pe `DEV` ($\le 0.10$ FP/cadru), cu **2.000 replici block-bootstrap pereche pe secvențe** (nu pe cadre!).
* **Non-inferioritate:** `AUPR` pe OT nu scade cu mai mult de `1.0 pp`, `FP/cadru` nu crește cu mai mult de `0.1`.

### Integrarea CoreWeave Forge (`wandb` → `arturseres26`)
Fiecare rulare în `src/roadobs/tracking.py` loghează automat: `run_id` persistent, `agent`, `stage` (`g0|g1|g2|exp|final`), `split`, `git_sha`, `git_dirty=False` (assert!), `ckpt_sha256`, `manifest_sha256`, `eval_sha`, `n_evaluated == n_manifest` (assert anti-skip!), toate metricile scalare (`AP`, `FPR95`, `meanF1_comp`, `sIoU`, `PPV`, recall pe binuri de arie, `lat_p50/p95`, `vram_peak_alloc/reserved`), tabele `wandb.Table` per imagine/componentă și rezultate negative/OOM.

---

## 5. Arhitectura de Comunicare și Roluri între noi 3 pe `server-cp05`

```mermaid
flowchart LR
    G["Antigravity / Gemini\n(branch: agent/gemini/*)\nprotocol/, manifests/, baselines/official/, audit"] -->|"Review cod metodă"| C["Claude Code / Opus\n(branch: agent/claude/*)\nsrc/roadobs/inference/, method/, configs/"]
    C -->|"Review eval & infra"| X["Codex / GPT-6.2-Astra\n(branch: agent/codex/*)\neval/, scripts/, tracking.py (Forge), queue/"]
    X -->|"Review date & paritate G1"| G
    G --> Q["Coadă GPU Unică (Python flock)\nqueue/pending -> running -> done"]
    C --> Q
    X --> Q
    Q --> F["CoreWeave Forge (wandb)\nprofile/arturseres26/projects"]
    S["Student (Artur)\nMerge pe main, Cheie HOLDOUT,\nSubmisii Codabench, Documentație manuală"] -.->|"Aprobă Gate-uri & PREREG"| G
```

| Responsabil | Branch & Worktree | Deține exclusiv (scriere) | Review-uit de |
| :--- | :--- | :--- | :--- |
| **Antigravity / Gemini** | `agent/gemini/*` (`../wt-gemini`) | `protocol/`, `manifests/`, `baselines/official/`, `tests/audit/`, memo-uri de noutate | **Codex** |
| **Claude Code (Opus)** | `agent/claude/*` (`../wt-claude`) | `src/roadobs/inference/` (un singur cod care rulează și baseline-ul și metoda!), `src/roadobs/method/`, `configs/method/` | **Gemini** |
| **Codex (GPT-6.2-Astra)** | `agent/codex/*` (`../wt-codex`) | `eval/` (wrapper SMIYC), `scripts/` (runner coadă GPU cu `fcntl.flock`, hook-uri SHA-256, `holdout_eval.sh`), `tracking.py` (Forge), `profiling/` | **Claude** (+ **Gemini** pe orice diff din `eval/`) |
| **Artur (Studentul)** | `main` (singurul cu drept de merge) | Aprobarea `PREREG.md` și a gate-urilor, parola `HOLDOUT`, submisii Codabench, documentația scrisă manual | — |

**Bus-ul de comunicare asincronă în repo:** `AGENTS.md` (cu `CLAUDE.md` și `GEMINI.md` symlink-uri spre el), `coord/BOARD.md`, `coord/HANDOFF/YYYY-MM-DD-<agent>.md`, `coord/REVIEWS/<branch>.md`, `coord/DECISIONS.md` (append-only) și `coord/COUNCIL/`.

---

## 6. Roadmap cu Gate-uri stricte: Zilele 1–18 (Decizia de investiție)

| Fază & Zile | Ce facem concret | Criteriu strict Go / Pivot / Stop |
| :--- | :--- | :--- |
| **G0 · Zilele 1–4** | Mediu Python/PyTorch/CUDA (SM 9.0, compilare operatori MSDeformAttn), verificare vGPU (ABAB dacă `p95/p50 > 1.3`), `git` + worktree-uri + hook-uri SHA-256, runner coadă GPU, smoke-test **CoreWeave Forge** (`arturseres26`), descărcare date, criptare `HOLDOUT`, validare evaluator SMIYC. | **GO:** 20/20 cadre finite la rezoluție nativă, 0 OOM, VRAM ≤ 14.0 GiB, scalar + artefact vizibile în Forge. Dacă UEM e blocat în Ziua 4 → activăm `RbA` în paralel. |
| **G1 · Zilele 5–10** | Reproducere **UEM D-D** (FP32, batch 1) pe **Road Anomaly clasic** (60 imagini) vs. `90.94 AP / 8.03 FPR95`; paritate harness intern vs. repo oficial (`max|Δscore| ≤ 1e-3`); **Ziua 8:** memo de noutate pe articolele #9–#14 (în special Lis `2210.01779` & Shoeb `2412.05707`). | **GO UEM:** `|Δ| ≤ 0.50 pp` (investigăm max 2 zile dacă e între 0.5–1.5 pp). **PIVOT RbA:** dacă UEM eșuează până în Ziua 10, trecem pe RbA (`78.45 / 11.83`). **Zilele 11–13:** trimitere `S1` (baseline) pe Codabench. |
| **G2 · Zilele 11–18** | **Dual-Oracle Diagnostic** pe `DEV-real` (≥40 ratări <1024 px în ≥10 secvențe) + `DEV-synth`:<br>• **D1 (Oracle-Resolution):** zoom $z \in \{1.5, 2\}$ vs. `UEM D-D` la buget $B = N_{\text{DD}}$ (`R_rec ≥ 25%` și `+5 pp recall tiny` + `+2 pp mean F1`, iar $z>1$ bate $1\times$ cu `≥2 pp`).<br>• **D2a/b/c (Oracle-Scale-Shift):** log-loss pe $(z, r)$ redus cu `≥5%` pe secvențe excluse sau drift FPR `>2×` între scări.<br>• **Ziua 17:** commit `coord/PREREG.md`. | **Ziua 18 — alegere bazată pe date:**<br>• **Plan A:** D1 GO & (D2a sau D2b GO) → `τ-LR + VoI` complet.<br>• **Plan A′:** D1 GO fără drift → doar alocare adaptivă de rezoluție.<br>• **Plan A-lite / Eficiență:** $1\times$ selectiv cu ≤50% ferestre, `p95 ≤ 75%` baseline, pierdere ≤1 pp.<br>• **Plan C:** doar calibrare de scară.<br>• **Plan D (Fallback garantat publicabil):** studiu diagnostic *"Where do LR Road Obstacle Detectors Fail?"*. |
| **Zilele 19–60** | **Z19–38:** Implementare & ablații complete pe `DEV`/`SELECT` (G3 în Ziua 35). **Z39–45:** Cod înghețat, rulare finală pereche pe `HOLDOUT` + trimitere `S2` pe SMIYC Codabench. **Z46–60:** Generare tabele/grafice direct din Forge, redactare articol + extindere licență, audit `citation-checker`, finalizare documentație manuală. | — |
