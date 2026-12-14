# SARCINI_ARTUR.md — Lista Vie de Sarcini Manuale (Fără AI)

> **Cum funcționează această listă:**
> Aici sunt **DOAR** lucrurile pe care trebuie să le faci tu manual (conturi, chei/parole, decizii și documentația scrisă de tine fără AI).
> **Când termini o sarcină, spune-mi în chat** (ex. *„Am terminat sarcina T-01 și rezumatul articolului 1”*) — eu o verific și o **șterg imediat din această listă**, ca să vezi mereu curat doar ce mai ai de făcut.

---

## 1. Urgente · Configurare Conturi & Acces (Zilele 1–2)

- [ ] **`T-02` · Autentificare GitHub pentru push automat către `SereSS26/LICENTA-ARTUR`:** Repo-ul local este deja inițializat pe `main` (cu `origin` setat pe `https://github.com/SereSS26/LICENTA-ARTUR.git`), dar serverul nu are încă credențiale GitHub pentru push. Configurează o cheie SSH sau rulează în terminalul serverului autentificarea cu un Personal Access Token (PAT fine-grained, doar pentru `LICENTA-ARTUR`), apoi rulează `git push -u origin main` din `/home/ai/Desktop/Artur1` (sau spune-mi când ai configurat cheia SSH și fac eu push-ul).
- [ ] **`T-03` · Cont pe SMIYC Codabench (pentru submisiile oficiale `S1` și `S2`):** Creează/verifică contul pe [segmentmeifyoucan.com/submit](https://segmentmeifyoucan.com/submit) (Codabench), ca să avem acces pregătit înainte de Ziua 12.
- [ ] **`T-04` · Parola privată pentru criptarea `HOLDOUT` (`age`):** Când terminăm descărcarea dataset-urilor (Zilele 2–3), vei seta tu local o parolă privată pentru `LaF-NoKnown` + `FS-LaF val`, ca agenții să nu poată vedea etichetele de `HOLDOUT` înainte de evaluarea finală.
- [ ] **`T-05` · Cont gratuit academic Cityscapes (pentru Săptămâna 2–3, `TRAIN`/`DEV-synth`):** Creează un cont gratuit cu emailul de facultate pe [cityscapes-dataset.com](https://www.cityscapes-dataset.com/) (nu blochează Zilele 1–10 / G0–G1, dar ne va trebui pentru `DEV-synth` la calibrarea celor ~7 parametri în G2).

---

## 2. Documentația scrisă 100% manual de tine (Fără AI · în `02_DOCUMENTATIE_ARTUR/latex/`)

> **Regulă:** PDF-urile se găsesc în `02_DOCUMENTATIE_ARTUR/papers/`. Scrii rezumatele în fișierele LaTeX pregătite în `02_DOCUMENTATIE_ARTUR/latex/rezumate/`. Citește **#1–#14 în primele 10–14 zile** (în special **#8 UEM** — articolul central — și **#9–#13** care stabilesc noutatea!).

### Lotul 1 · Fundamente & Benchmark-uri (Zilele 1–7)
- [ ] **`DOC-01`** · Citește și rezumă manual în `rezumate/01_LostAndFound.tex` — *Lost and Found* (Pinggera et al., IROS 2016, `1609.04653`)
- [ ] **`DOC-02`** · Citește și rezumă manual în `rezumate/02_Fishyscapes.tex` — *The Fishyscapes Benchmark* (Blum et al., IJCV 2021, `1904.03215`)
- [ ] **`DOC-03`** · Citește și rezumă manual în `rezumate/03_SegmentMeIfYouCan.tex` — *SegmentMeIfYouCan* (Chan et al., NeurIPS 2021, `2104.14812`)
- [ ] **`DOC-04`** · Citește și rezumă manual în `rezumate/04_OutlierExposure.tex` — *Deep Anomaly Detection with Outlier Exposure* (Hendrycks et al., ICLR 2019, `1812.04606`)
- [ ] **`DOC-05`** · Citește și rezumă manual în `rezumate/05_LikelihoodRatios_Ren2019.tex` — *Likelihood Ratios for OOD Detection* (Ren et al., NeurIPS 2019, `1906.02845`)
- [ ] **`DOC-06`** · Citește și rezumă manual în `rezumate/06_Mask2Former.tex` — *Mask2Former* (Cheng et al., CVPR 2022, `2112.01527`)
- [ ] **`DOC-07`** · Citește și rezumă manual în `rezumate/07_DINOv2.tex` — *DINOv2* (Oquab et al., 2023, `2304.07193`)

### Lotul 2 · ⭐ Articolul Central & Concurenții Direcți (Zilele 8–14 — critic înainte de `PREREG.md`!)
- [ ] **`DOC-08` (⭐ CENTRAL)** · Citește foarte atent (2 zile) și rezumă manual în `rezumate/08_UEM_CENTRAL.tex` — *UEM: A Likelihood Ratio-Based Approach to Segmenting Unknown Objects* (Nayal et al., IJCV 2025, `2409.06424`)
- [ ] **`DOC-09`** · Citește și rezumă manual în `rezumate/09_Shoeb_VISAPP2025.tex` — *Segment-Level Road Obstacle Detection Using VFM Priors and Likelihood Ratios* (Shoeb et al., VISAPP 2025, `2412.05707`)
- [ ] **`DOC-10`** · Citește și rezumă manual în `rezumate/10_Holle_ULRE_2025.tex` — *Uncertainty-Aware Likelihood Ratio Estimation (ULRE)* (Holle et al., ICCVW 2025, `2508.00587`)
- [ ] **`DOC-11`** · Citește și rezumă manual în `rezumate/11_Lis_PerspectiveAware.tex` — *Perspective Aware Road Obstacle Detection* (Lis et al., RA-L 2023, `2210.01779`)
- [ ] **`DOC-12`** · Citește și rezumă manual în `rezumate/12_SAHI.tex` — *SAHI: Slicing Aided Hyper Inference* (Akyon et al., ICIP 2022, `2202.06934`)
- [ ] **`DOC-13`** · Citește și rezumă manual în `rezumate/13_MagNet.tex` — *MagNet: Progressive Semantic Segmentation* (Huynh et al., CVPR 2021, `2104.03778`)
- [ ] **`DOC-14`** · Citește și rezumă manual în `rezumate/14_RbA.tex` — *RbA: Segmenting Unknown Regions Rejected by All* (Nayal et al., ICCV 2023, `2211.14293`)

### Lotul 3 · Frontiera SOTA 2023–2026 (Zilele 15–24)
- [ ] **`DOC-15`** · Citește și rezumă manual în `rezumate/15_Mask2Anomaly.tex` — *Mask2Anomaly* (Rai et al., ICCV 2023 Oral, `2307.13316`)
- [ ] **`DOC-16`** · Citește și rezumă manual în `rezumate/16_UNO.tex` — *UNO: Ensembling Uncertainty with Negative Objectness* (Delić et al., BMVC 2024, `2402.15374`)
- [ ] **`DOC-17`** · Citește și rezumă manual în `rezumate/17_PixOOD.tex` — *PixOOD: Pixel-Level Out-of-Distribution Detection* (Vojíř et al., ECCV 2024, `2405.19882`)
- [ ] **`DOC-18`** · Citește și rezumă manual în `rezumate/18_S2M.tex` — *S2M: Segment Every Out-of-Distribution Object* (Zhao et al., CVPR 2024, `2311.16516`)
- [ ] **`DOC-19`** · Citește și rezumă manual în `rezumate/19_DetSeg_ICCV2025.tex` — *DetSeg: Beyond Pixel Uncertainty* (Zhu et al., ICCV 2025, `DOI:10.1109/ICCV51701.2025.00793`)
- [ ] **`DOC-20`** · Citește și rezumă manual în `rezumate/20_SAFe_2026.tex` — *SAFe: Segment-guided Aggregation of Feature Densities* (Preprint sept. 2026, `2609.24204`)
- [ ] **`DOC-21` (Bonus 2026 · Validare generalitate)** · Citește și rezumă manual în `rezumate/21_FlowCLAS_WACV2026.tex` — *FlowCLAS: Enhancing Normalizing Flow-Based Anomaly Segmentation Via Contrastive Learning* (WACV 2026)

---

## 3. Gate-uri & Decizii de Aprobare (pe parcursul celor 60 de zile)

- [ ] **`GATE-G0` (Ziua 4):** Verifică în CoreWeave Forge (`arturseres26`) apariția primului run de smoke-test și aprobă trecerea la G1.
- [ ] **`GATE-G1` (Ziua 10):** Aprobă paritatea `UEM D-D` pe Road Anomaly clasic (`90.94 AP / 8.03 FPR95 ± 0.50 pp`) și trimite pachetul `S1` (baseline) pe SMIYC Codabench (Zilele 11–13).
- [ ] **`GATE-G2` (Zilele 17–18):** Aprobă `PREREG.md` și semnează în `DECISIONS.md` decizia bazată pe datele Dual-Oracle (`Plan A / A' / A-lite / C / D`).
- [ ] **`GATE-FINAL` (Zilele 42–45):** Rulează cu parola ta `holdout_eval.sh` pe `HOLDOUT` și încarcă submisia finală `S2` pe SMIYC Codabench.
