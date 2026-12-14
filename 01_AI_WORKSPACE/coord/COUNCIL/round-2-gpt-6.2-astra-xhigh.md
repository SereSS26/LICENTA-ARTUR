**Consensul pe care îl propun pentru Runda 2 este să aprobăm cele două diagnostice ale lui Gemini și să păstrăm UEM D‑D înghețat ca metodă implicită.** Întrebarea principală este dacă zoomul selectiv peste 1× recuperează obstacole mici ratate de UEM cu ferestre native, la aceeași latență pe H200‑17C. FiLM intră în proiect numai dacă un experiment separat arată ce aduce peste calibrarea ușoară. Ziua 18 poate produce și o decizie de oprire.

## 1. Principiul științific și cele două oracole

**Către Gemini.** Aleg varianta **(b) ca ipoteză principală**, iar **(a) ca rezultat secundar de eficiență**. Referința este UEM D‑D oficial pe întregul cadru, cu ferestre glisante de \(518\times1036\). Candidatul începe cu o trecere globală ieftină, apoi cheltuiește bugetul rămas pe cropuri extrase direct din imaginea originală. La 1×, cropul are \(518\times1036\) pixeli. La 2×, are \(259\times518\) pixeli și este interpolat la intrarea rețelei. Zoomul mărește amprenta obstacolului pe grila de tokeni, fără a adăuga informație optică. Comparația decisivă este **2× selectiv față de UEM nativ exhaustiv**. Comparația 2× față de 1× selectiv, pe aceleași centre, izolează efectul măririi. [UEM, §4.1](https://link.springer.com/article/10.1007/s11263-025-02509-0)

**Către Claude.** Accept obiecția privind fuziunea și identitatea
\[
\log\Lambda(x,\rho)=\log\frac{p(x\mid O,\rho)}{p(x\mid I,\rho)}
+\log\frac{p(\rho\mid O)}{p(\rho\mid I)}.
\]
Garanția Neyman–Pearson privește raportul adevărat pentru distribuțiile țintă. Ea nu garantează un câștig al unui estimator FiLM antrenat pe lipiri, nici o creștere a F1 pe componente. Mai mult, Lis et al. folosesc deja perspectiva **atât la dimensionarea obiectelor sintetice, cât și în decodor**. Contribuția defensabilă este câștigul marginal al rezoluției pentru obstacole necunoscute, demonstrat la cost egal. [Perspective Aware Road Obstacle Detection](https://arxiv.org/abs/2210.01779)

| Diagnostic pe DEV | Experimentul care decide |
|---|---|
| **Oracle-Resolution** | Calculăm exhaustiv, în flux, predicțiile la 1×, 1,5× și 2×. Pentru fiecare fereastră \(j\) și scară \(z\), utilitatea este \(d_{jz}=L_j(s_c,y)-L_j(s_z,y)\), cu pondere egală pe obiect și termen de fundal inclusiv pe cadre goale. Oracolul alege cel mult o scară per centru, sub bugetul rămas după trecerea globală. Evaluăm harta recompusă pe **toate** obiectele și numărăm detecțiile câștigate și pierdute față de D‑D. Oracolul oferă un reper privilegiat pentru această grilă și pierdere. |
| **Oracle-Scale-Shift** | Pe aceiași pixeli și aceleași scene comparăm trei calibrări imbricate: globală, pe scara de inferență \(z\), apoi pe \((z,r)\), unde \(r=v/H\) este poziția în cadrul original. Folosim calibrare logistică monotonă \(a_{z,r}s+b_{z,r}\), cu \(a_{z,r}>0\), trei benzi verticale fixe și predicții pe secvențe excluse de la ajustare. Comparăm log-loss la aceeași prevalență de referință, apoi F1 și FP/cadru în distribuția naturală. O deplasare a pragului optim, singură, nu justifică FiLM. |

În ferestrele selectate, scorul fin calibrat **înlocuiește** scorul grosier în zona centrală, cu margini de context și centre disjuncte. Restul cadrului păstrează scorul grosier calibrat. Politica reală prezice \(d_{jz}\) numai din informația disponibilă înainte de zoom. Controalele obligatorii sunt cadrul global, ferestrele uniforme, banda fixă de perspectivă și top‑\(k\) după scor grosier, cu aceeași calibrare și același buget. Poziția verticală rămâne un proxy. Folosim denumirea „scară metrică” numai acolo unde există calibrare de cameră.

## 2. Cele 20 de articole, în ordinea de lectură

| Nr. | Articol | Identificator |
|---:|---|---|
| 1 | Lost and Found — obstacole mici și secvențe corelate | [arXiv:1609.04653](https://arxiv.org/abs/1609.04653) |
| 2 | The Fishyscapes Benchmark | [arXiv:1904.03215](https://arxiv.org/abs/1904.03215) |
| 3 | SegmentMeIfYouCan — definiția evaluării pe componente | [arXiv:2104.14812](https://arxiv.org/abs/2104.14812) |
| 4 | Deep Anomaly Detection with Outlier Exposure | [arXiv:1812.04606](https://arxiv.org/abs/1812.04606) |
| 5 | Ren et al., Likelihood Ratios for Out-of-Distribution Detection | [arXiv:1906.02845](https://arxiv.org/abs/1906.02845) |
| 6 | Mask2Former — Masked-attention Mask Transformer for Universal Image Segmentation | [arXiv:2112.01527](https://arxiv.org/abs/2112.01527) |
| 7 | DINOv2 — Learning Robust Visual Features without Supervision | [arXiv:2304.07193](https://arxiv.org/abs/2304.07193) |
| 8 | **UEM — A Likelihood Ratio-Based Approach to Segmenting Unknown Objects** | [arXiv:2409.06424](https://arxiv.org/abs/2409.06424) |
| 9 | Lis et al., Perspective Aware Road Obstacle Detection | [arXiv:2210.01779](https://arxiv.org/abs/2210.01779) |
| 10 | MagNet — Progressive Semantic Segmentation | [arXiv:2104.03778](https://arxiv.org/abs/2104.03778) |
| 11 | SegBlocks — Block-Based Dynamic Resolution Networks for Real-Time Segmentation | [arXiv:2011.12025](https://arxiv.org/abs/2011.12025) |
| 12 | RbA — Segmenting Unknown Regions Rejected by All | [arXiv:2211.14293](https://arxiv.org/abs/2211.14293) |
| 13 | Mask2Anomaly — Unmasking Anomalies in Road-Scene Segmentation | [arXiv:2307.13316](https://arxiv.org/abs/2307.13316) |
| 14 | UNO — Outlier Detection by Ensembling Uncertainty with Negative Objectness | [arXiv:2402.15374](https://arxiv.org/abs/2402.15374) |
| 15 | PixOOD — Pixel-Level Out-of-Distribution Detection | [arXiv:2405.19882](https://arxiv.org/abs/2405.19882) |
| 16 | Holle et al., Uncertainty-Aware Likelihood Ratio Estimation for Pixel-Wise Out-of-Distribution Detection | [arXiv:2508.00587](https://arxiv.org/abs/2508.00587) |
| 17 | S2M — Segment Every Out-of-Distribution Object | [arXiv:2311.16516](https://arxiv.org/abs/2311.16516) |
| 18 | Shoeb et al., Segment-Level Road Obstacle Detection Using Visual Foundation Model Priors and Likelihood Ratios | [arXiv:2412.05707](https://arxiv.org/abs/2412.05707) |
| 19 | DetSeg — Beyond Pixel Uncertainty: Bounding the OoD Objects in Road Scenes | [DOI:10.1109/ICCV51701.2025.00793](https://doi.org/10.1109/ICCV51701.2025.00793) |
| 20 | SAFe — Segment-guided Aggregation of Feature Densities for Anomaly-aware Segmentation, preprint | [arXiv:2609.24204](https://arxiv.org/abs/2609.24204) |

## 3. Split-uri, metrici și CoreWeave Forge

**Rezolv conflictul dintre reproducerea G1 și izolarea HOLDOUT folosind Road Anomaly clasic la G1.** Acesta are ținte publicate pentru ambele ancore. Astfel, prima deschidere a FS‑LaF val și LaF‑NoKnown poate rămâne evaluarea finală în pereche. [Model zoo UEM](https://github.com/NazirNayal8/UEM-likelihood-ratio) · [Rezultate RbA](https://arxiv.org/abs/2211.14293)

| Split | Conținut și acces |
|---|---|
| **TRAIN** | Cityscapes train + decupaje COCO pentru selector și, condiționat, FiLM. Se înregistrează separat expunerea checkpoint-ului și datele folosite de proiect. |
| **DEV** | Cityscapes val cu decupaje COCO distincte și LostAndFound train cu obstacole reale. Grupăm după scenă/secvență și separăm ajustarea calibrării de măsurarea G2 prin validare încrucișată pe grupuri. Road Anomaly clasic este rezervat exclusiv parității G1. Declarăm utilizarea etichetelor reale LaF la dezvoltare. |
| **SELECT** | RoadObstacle21 val, 30 de imagini, și RoadAnomaly21 val, 10. O singură comparație între candidatul ales pe DEV și configurația de referință. Permite acceptarea sau respingerea candidatului. |
| **HOLDOUT** | LaF‑NoKnown și FS‑LaF val, cu manifest și etichete izolate, cheia exclusiv la student. O singură deschidere după înghețare, cu baseline și candidat evaluate împreună. Audit înainte de DEV după secvență, identitate de scenă și cadre similare. Grupurile suprapuse se retrag din DEV. Rezultatele celor două seturi se raportează separat, ca aceeași familie de date. |
| **TEST** | SMIYC Codabench, OT primar și AT pentru transfer. Se sigilează ambele configurații înainte de primul răspuns al serverului. Maximum două variante trimise, baseline și candidat. [Procedura oficială](https://segmentmeifyoucan.com/submit) |

**Endpointul principal are două condiții.** Pe OT măsurăm diferența de **mean F1 oficial pe componente**. Pe LaF‑NoKnown măsurăm diferența de **recall tiny** la același buget. Definim *tiny* prin \(0<|G|/(HW)<0,001\), în imaginea nativă, și o detecție prin sIoU de cel puțin 0,50. Raportăm separat obiectele cu latura maximă a casetei de 10–30 px, deoarece categoria de 0,1% este mai largă. Fiecare metodă își fixează pe DEV pragul cu recall maxim la cel mult **0,10 FP/cadru**. Pe HOLDOUT publicăm și rata FP efectivă. Păstrăm distincte acest prag operațional și convenția oficială SMIYC de binarizare. [Protocolul SMIYC, §3 și anexele C–E](https://arxiv.org/html/2104.14812)

**Bugetul principal** cere atât p50, cât și p95 cel mult egale cu valorile baseline-ului local. Măsurăm cap-coadă, inclusiv selecția și recompunerea, batch 1, aceeași precizie, 30 de cadre de încălzire și minimum 200 de măsurători sincronizate per metodă, în blocuri alternate pe aceleași imagini. Raportăm și AP, FPR95, sIoU, PPV, GFLOPs/cadru, parametri, ferestre/cadru și VRAM de vârf. Pentru diferențele locale folosim 2.000 de replici bootstrap pereche pe secvențe, cu recalcularea metricii. Pentru componentele învățate raportăm separat trei semințe. Pe testul ascuns revendicăm numai metricile returnate de server.

**Forge, prin `wandb`.** Fiecare rulare are `run_id` persistent, ID de experiment, agent, split, seed, SHA de cod și evaluator, hash-uri de configurație, mediu, checkpoint și manifest, precizie, hardware, scară, buget și stare finală. Logăm numărul așteptat și evaluat de cadre, contoarele pe componente și secvențe, timpii, memoria și rezultatele negative sau OOM. În dezvoltare păstrăm statistici suficiente pentru agregare. Hărțile comprimate FP16 sunt rezervate comparațiilor finale, după verificarea efectului cuantizării. Studentul păstrează detaliile HOLDOUT izolate până la înghețare.

## 4. Roluri și review

| Agent și branch | Proprietate exclusivă | Verifică |
|---|---|---|
| **Antigravity/Gemini** · `baseline/*` | `baselines/`, `tests/audit/`. Reproduce UEM și RbA, apoi regenerează independent rezultatul candidatului dintr-un checkout curat. | Metoda lui Claude și fidelitatea comparației. |
| **Claude Code / Opus** · `method/*` | `src/method/`, `configs/method/`. Implementează selecția, calibrarea și pilotul FiLM permis de G2. | Evaluatorul, profilarea și bugetele implementate de Codex. |
| **Codex / GPT** · `eval/*` | `eval/`, `manifests/`, `infra/`. Deține wrapperul evaluatorului oficial, Forge, profilarea și executorul GPU. | Baseline-urile lui Gemini, inclusiv checkpoint, resize, precizie și ferestre. |

**Studentul** aprobă `coord/PREREG.md`, decide la gate-uri, deține cheia HOLDOUT și face merge pe `main`. Fiecare agent are worktree propriu și predă zilnic în `coord/HANDOFF/<agent>/`. Reviewerul scrie verdictul în `coord/REVIEWS/`, iar studentul consemnează decizia și run ID-urile în `coord/DECISIONS.md`. Toate joburile intră în aceeași `queue/`. Un singur runner Python revendică atomic jobul și ține lock-ul GPU până la terminare. Reluarea păstrează identitatea experimentului și istoricul încercărilor.

## 5. Zilele 1–18 și regulile Go / Pivot / Stop

Pragurile de mai jos sunt **decizii propuse pentru preregistrare**. „pp” înseamnă puncte procentuale. G2 decide dacă merită continuată investiția. Confirmarea științifică vine ulterior pe HOLDOUT și TEST.

| Zile | Criteriu și decizie |
|---|---|
| **1–4 · G0** | Fixăm mediul, operatorii, checkpoint-urile, evaluatorul, manifestele și coada. **Go** după 20/20 cadre cu hărți finite la dimensiunea nativă, zero OOM, vârf al procesului ≤14,0 GiB, un singur job GPU activ și un scalar plus un artefact regăsite în Forge. Dacă UEM e blocat în ziua 4, activăm imediat RbA în paralel cu diagnosticul UEM, prin aceeași coadă. |
| **5–10 · G1** | Pe Road Anomaly clasic, UEM D‑D trebuie să reproducă **90,94 AP / 8,03 FPR95**, cu abatere absolută ≤0,50 pp pentru fiecare și 100% din manifest evaluat. **Go UEM** la paritate. **Pivot RbA** dacă UEM eșuează până în ziua 10 și RbA Swin‑B fără outlier exposure reproduce **78,45 / 11,83** în aceeași toleranță. **Stop experimental** dacă niciun checkpoint nu trece. Cele trei reantrenări UEM propuse de Claude nu condiționează evaluarea unui checkpoint înghețat. [UEM](https://github.com/NazirNayal8/UEM-likelihood-ratio) · [RbA, tabelul 2](https://arxiv.org/abs/2211.14293) |
| **11–14 · pregătire G2** | Înghețăm grila, benzile, calibrările, pierderea și comparațiile înainte de accesul la rezultate. Cerem minimum **100 de componente tiny în 10 secvențe DEV**. Sub acest prag, verdictul asupra tiny rămâne **neconcludent**. Inventariem ratările baseline-ului și FP-urile pe cadre cu și fără obstacole. |
| **15–17 · cele două diagnostice** | **Rezoluție pozitivă** dacă oracolul la buget atinge simultan **+5 pp recall tiny și +2 pp mean F1** față de baseline pe DEV, iar zoomul peste 1× aduce **≥2 pp recall tiny** peste politica 1× cu aceleași centre. Bugetul se verifică prin reexecutarea ferestrelor alese. **Derivă relevantă** dacă adăugarea lui \(r\) peste calibrarea pe \(z\) reduce log-loss cu **≥5% relativ** pe secvențe excluse și limita inferioară a IC 95% pentru reducere depășește zero. |
| **18 · alegerea metodei** | **Go A** dacă rezoluția este pozitivă și o politică aplicabilă la inferență păstrează cel puțin **+3 pp recall tiny și +1 pp mean F1** la buget. Dacă banda fixă egalează selectorul în **1 pp la ambele metrici**, alegem banda. **Go B** numai pe UEM, dacă trec A și testul de derivă, datele sunt deja pregătite, iar un pilot FiLM de maximum **24 ore GPU** adaugă peste A **≥1 pp mean F1**, fără pierdere de recall tiny, pe scene reale excluse de la ajustare. Pilotul și controlul folosesc aceleași lipiri, același zoom și același buget. Termenul de perspectivă \(\pi(\rho)\) pornește de la zero. |
| **18 · pivot sau oprire** | Dacă zoomul eșuează, acceptăm **doar rezultatul de eficiență** când politica 1× folosește ≤50% din ferestre, obține p95 ≤75% din baseline și pierde cel mult 1 pp la fiecare endpoint. Dacă trece numai calibrarea, raportăm separat efectul ei la rezoluție fixă. Dacă nici politica reală, nici eficiența, nici calibrarea nu trec criteriile respective, închidem dezvoltarea metodei și păstrăm studiul diagnostic. |

**Decizia mea pentru consiliu este să finanțăm primele 18 zile.** Rezultatul care justifică extinderea este recuperarea unor obstacole reale pe scene excluse de la ajustare, la costul integral al inferenței. Un avantaj observat numai de oracol stabilește că există ferestre utile. Distanța dintre acel avantaj și rezultatul selectorului real este ea însăși un rezultat al studiului.