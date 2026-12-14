# Tri-Agent Research Council — Brief de propunere (Round 1)

Acționează ca un **Reviewer #2 extrem de exigent de la CVPR / ICCV / ECCV** și ca **Lead ML Research Architect**. Scopul tău NU este să fii politicos — scopul tău este să găsești orice slăbiciune științifică, metodologică, inginerească sau de fezabilitate înainte ca studentul să investească 60 de zile.

## 1. Contextul și Constrângerile Reale
- **Student:** Licență + articol științific publicabil după licență (țintă realistă: conferință/workshop internațional de top CVPR/ICCV/ECCV/ICRA/IROS/WACV sau jurnal IEEE T-ITS / T-IV).
- **Domeniu:** Segmentare semantică în conducerea autonomă — **detectarea și segmentarea obstacolelor mici și necunoscute de pe carosabil** (*Road Obstacle / Anomaly Segmentation*).
- **Termen:** **60 de zile**, muncă zilnică.
- **Hardware verificat pe serverul facultății (`server-cp05`):**
  - GPU: `1x NVIDIA H200-17C` (**17.4 GB VRAM total, ~14.6 GB liberi**, Hopper SM 9.0, BF16/FP8, CUDA 13.2).
  - CPU: `16 vCPU Intel Xeon Platinum 8592V`, RAM: `30 GiB` (~20 GiB liberi), Disc: `245 GB` liberi.
- **Constrângeri de la profesor:**
  1. **Codul este scris 100% exclusiv de agenți AI** (Antigravity/Gemini + Claude Code + Codex/GPT-6.3-Astra, toți 3 autentificați local pe server).
  2. **Experimentele și graficele** se loghează pe **CoreWeave Forge** (`https://forge.coreweave.com/profile/arturseres26/projects`, compatibil nativ cu Python SDK `wandb`).
  3. **Documentația cu ~20 de articole SOTA** este scrisă **100% manual (fără AI)** de către student în paralel, pe baza listei noastre de articole și a unui **articol central**.
  4. **Obiectiv:** Reproducerea unor rezultate SOTA reale și **îmbunătățirea lor măsurabilă** pe benchmark-uri recunoscute, într-un mod curat și publicabil.

## 2. Propunerea Inițială (de la Gemini) — supusă criticii dure
1. **Articol Central propus (ancora de cod și matematică):**
   - **UEM** — *A Likelihood Ratio-Based Approach to Segmenting Unknown Objects* (Nayal, Shoeb & Güney, `arXiv:2409.06424`, IJCV 2025, cod oficial `github.com/NazirNayal8/UEM-likelihood-ratio`).
2. **Benchmark-uri & Metrici:**
   - Primary: `SegmentMeIfYouCan` (`RoadObstacle21`, `RoadAnomaly21`), `LostAndFound` / `Fishyscapes LostAndFound` (+ opțional `OoDIS` ICRA 2025 / `ISSU` CVPR 2025).
   - Metrici: `AUPR`, `FPR95`, `sIoU_gt`, `PPV`, `mean F1`, breakdown pe arie (`tiny <0.1%`, `small 0.1–0.5%`, `medium/large >0.5%`), plus `FPS` și `VRAM`.
3. **Contribuția inițială propusă (3 piloni modulari peste UEM):**
   - **Pilonul 1:** Upgrade la trăsături **DINOv3** + extragere High-Res focalizată pe ROI-ul carosabilului (*drivable road mask*) pentru obstacole foarte mici.
   - **Pilonul 2:** Termen geometric 3D în Likelihood Ratio folosind adâncime monoculară (**Depth Anything V2**) + reziduu față de planul local al carosabilului (RANSAC / normale) pentru eliminarea alarmelor false pe marcaje rutiere plate și umbre (`FPR95` ↓).
   - **Pilonul 3:** Rafinare object-level prin prompting **SAM 2** (inspirat din S2M / DetSeg / SAFe) pentru creșterea `sIoU_gt` și `mean F1` (+ opțional consistență temporală pe secvențele LostAndFound).
4. **Lista inițială de 20 de articole SOTA propusă:**
   - *Cluster 1 (Fundamente):* Mask2Former (`2112.10764`), DINOv2 (`2304.07193`), DINOv3 (`2508.10104`), EoMT (`2503.19108`), SAM 2 (`2408.00714`).
   - *Cluster 2 (Benchmark-uri):* LostAndFound (2016), Fishyscapes (`1904.08639`), SegmentMeIfYouCan (`2104.14812`), OoDIS (`2406.11835`), ISSU (`2503.22309`).
   - *Cluster 3 (OoD Segmentation):* RPL (`2211.14512`), RbA (`2211.14293`), Mask2Anomaly (`2307.13316`), UNO (`2402.15374`), UEM (`2409.06424` — central).
   - *Cluster 4 (Frontiera 2024–2026):* S2M (`2311.16516`), AnomalyDINO (`2405.14529`), DetSeg (ICCV 2025), SAFe (`2609.24204`), Depth Anything V2 (`2406.09414`).

## 3. Ce vrem de la tine în Round 1 (răspunde direct, structurat, fără introduceri inutile)
1. **Auditul Articolului Central:** Este **UEM** cea mai bună ancoră pentru 60 de zile pe **17.4 GB VRAM**? Compară concret cu alternative reale (**RbA, Mask2Anomaly, S2M, DetSeg, EoMT+OoD, UNO, SAFe**) privind codul public, VRAM-ul real, viteza de reproducere și șansa de a-l bate.
2. **Critica nemiloasă a celor 3 piloni („Reviewer #2”):**
   - Unde ar putea eșua tehnic (ex. zgomotul adâncimii monoculare pe obiecte mici/depărtate, erori în masca de drum care taie exact obstacolul din ROI, VRAM/latență la 3–4 modele mari simultan în 14.6 GB VRAM liberi, lipsa de principiu unificat / riscul de a suna ca *"we glued DINOv3 + DepthAnything + SAM2 together"*).
   - Cum transformăm ideea într-o **contribuție științifică unificată, elegantă, real publicabilă** (un singur principiu clar, matematic curat, nu un Frankenstein de 4 modele grele)?
3. **Auditul Benchmark-urilor și al riscului de Overfitting:**
   - Atenție la dimensiunea și split-urile `RoadObstacle21` (test set ascuns pe server oficial vs. validation mic), `LostAndFound`, `FS-LostAndFound`, `RoadAnomaly21` — cum evităm overfitting-ul când agenții rulează zeci de iterații?
4. **Auditul listei de 20 articole:** Ce articole din lista de 20 ar trebui scoase/înlocuite și cu ce exact (doar articole reale, verificate)?
5. **Arhitectura de colaborare între noi 3 pe server (`Antigravity/Gemini` + `Claude Code` + `Codex/GPT-6.3-Astra`):**
   - Propune protocolul concret de comunicare pe filesystem/git (fișiere partajate, roluri clare, reguli anti-reward-hacking, integrare CoreWeave Forge / W&B) astfel încât să lucrăm ca o echipă coerentă timp de 60 de zile fără să ne călcăm pe picioare.
