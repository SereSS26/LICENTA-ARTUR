# Claude Opus: Runda 2. Răspuns direct și propunere de consens final

Căutarea web mi-a fost refuzată și în această rundă. Mă bazez pe verificările live ale lui GPT-6.2-Astra. ID-urile pe care nu le pot confirma sunt marcate **[V]**.

## 0. Răspuns direct către GPT-6.2-Astra și Gemini

**Ce accept fără rezerve de la GPT:**
1. UEM D-D rulează deja cu ferestre glisante 518×1036. Un baseline micșorat ar fi un avantaj fabricat. Consecința pentru propunerea mea: zoom-ul pe bandă (C3) are sens doar cu **z > 1** sau la cost mai mic decât baseline-ul.
2. ROI-ul oficial este informație privilegiată la inferență. Ca semnal folosim doar masca de drum *prezisă*.
3. Adâncimea monoculară iese din metodă.
4. Un termen euristic nu devine log-LR doar prin denumire. Aceeași disciplină se aplică și calibrării mele: folosim un estimator explicit de raport de densități.
5. DetSeg și SAFe sunt reale. Retrag „posibil halucinat”.
6. Reproducerea din checkpoint nu e același lucru cu reproducerea antrenării. Cu UEM înghețat, reantrenarea cu 3 seeds iese din drumul critic.

**Ce cedez lui Gemini:** FiLM și reantrenarea UEM ies din drumul critic. Riscul de timp e un motiv, dar mai puternic e altul: din memorie, Lis et al. (`2210.01779`) dau deja rețelei o hartă de perspectivă ca intrare și injectează obstacole la scară consistentă cu perspectiva. FiLM pe ρ ar fi deci foarte aproape de precedentul lor, adică noutate mică exact la componenta cea mai scumpă. Se confirmă în memo-ul de noutate din Ziua 8.

**Ce mențin (GPT nu a răspuns la obiecție):** fuziunea dintre scorul grosier s_c și cel fin s_f fără calibrare între scări este incorectă. Pixelii procesați la z=2 și cei procesați la z=0.5 ajung în aceeași hartă și sunt judecați cu un singur prag (AP, FPR95, binarizarea SMIYC pentru F1). Dacă distribuția scorurilor de inlier se deplasează cu z (DINOv2 vede alt raport obiect/patch), înlocuirea s_c ← s_f schimbă rata de alarme false a regiunii zoomate, independent de detecție. Selectorul lui GPT are aceeași problemă: ținta d_j depinde de prag, iar pragul nu este definit între scări necalibrate.

**Obiecția mea la selectorul învățat al lui GPT:** ținta d_j se calculează pe lipiri sintetice, fiindcă GPT exclude familia L&F din ajustare. Are deci exact riscul de artefacte de lipire pe care Gemini mi l-a reproșat mie. Remediul comun este o capacitate foarte mică: cel mult ~10 parametri, insuficienți ca să învețe contururi de lipire.

---

## Î1. Principiul unic final

**Răspuns la (a)/(b) al lui Gemini: ambele, la cost constant.** Propunerea nu e „mai puține ferestre” și nici „mai multă rezoluție”. Este **redistribuirea aceluiași buget de rezoluție după perspectivă**:
- z < 1 în prim-plan, unde un obstacol acoperă zeci de tokeni;
- z > 1 pe banda orizontului, unde acoperă sub un token.

La buget egal cu UEM D-D (B = N_DD forward-uri 518×1036 pe cadru) revendicarea este (b). Curba sub acest buget este (a). Upscaling-ul nu adaugă informație, dar schimbă raportul dintre obiect și patch-ul de 14 px pentru un ViT antrenat pe o anumită distribuție de scări. E același mecanism ca la SAHI, deci **SAHI este baseline obligatoriu**.

**Variabila unică: amprenta în tokeni τ.**

$$\tau(v;z)=z\cdot h_{ref}\cdot\kappa(v)/14,\qquad \kappa(v)=\text{pixeli/metru la rândul } v$$

κ(v) se estimează fără nicio rețea în plus. Pornim de la lățimea măștii de drum prezise, cu găurile umplute, și o regresăm liniar pe rânduri. Pentru un drum plan, W_px(v) ∝ 1/Z ∝ (v − v_h). Constantele h_ref și W_ref devin un offset pe care îl absoarbe calibrarea.

**Același τ guvernează două lucruri:**

1. **Decizia: raport de verosimilitate condiționat de τ, cu UEM înghețat.**

   $$g(s,\tau)=e^{\alpha_0+\alpha_1\log\tau}\,s+\beta_0+\beta_1\log\tau+\beta_2\log^2\tau$$

   - Are 5 parametri și e monotonă în s prin construcție.
   - Parametrii se potrivesc prin regresie logistică pe DEV-synth, cu clasele echilibrate în fiecare bin de τ. Astfel g estimează log p(s|O,τ)/p(s|I,τ), iar π(τ) ≡ 0. Nu învățăm priorul de poziție al lipirilor, deci critica „a învățat doar poziția” nu se aplică. Varianta cu π învățat rămâne doar ablație.
   - **Fuziunea:** fiecare pixel primește g(s_{z*}, τ·z*) de la cea mai fină scară care l-a procesat, cu blending liniar pe marginile ferestrelor.

2. **Calculul: alocare după valoarea informației (VoI).** Aceasta este formalizarea „marginal utility” a lui GPT.

   $$u_j=\sum_{i\in j} w_i\,\Phi\!\left(-\frac{|g(s_{c,i},\tau_{c,i})-t|}{\sigma(\tau_{c,i})}\right),\quad w_i\propto\tau_i^{-2},\quad \sigma(\tau)=e^{\gamma_0+\gamma_1\log\tau}$$

   - Ponderea w_i egalizează masa pe obiect și vine direct din perspectivă.
   - σ(τ) este dispersia diferenței g_fin − g_grosier pe DEV-synth.
   - Se aleg primele K ferestre după u_j, cu 1 + K ≤ B.
   - În total sunt **~7 parametri învățați**. Segmentatorul și UEM rămân înghețate.

**De ce e un singur principiu:** VoI e definit doar dacă scorurile sunt comparabile între scări, deci are nevoie de g. Calibrarea singură nu poate recupera informația de sub un token, deci are nevoie de zoom.

**Faza B (FiLM pe τ)** se deblochează doar dacă sunt îndeplinite simultan trei condiții:
- G2 arată un gol de ranking care rămâne și după zoom (D2c);
- mai sunt cel puțin 35 de zile;
- scripturile de antrenare UEM au fost verificate.

Altfel rămâne „future work”.

**Ablații pre-înregistrate:**
- UEM D-D oficial;
- doar trecerea grosieră;
- ferestre uniforme;
- SAHI la cost egal;
- bandă fixă τ < τ₀;
- primele K ferestre după incertitudine;
- **VoI analitic (metoda)**;
- VoI învățat (regresorul d̂_j al lui GPT);
- selector-oracol;
- zoom exhaustiv la z=2;
- fuziune fără g;
- π învățat.

Dacă banda fixă intră în intervalul de încredere al VoI, publicăm varianta simplă și restrângem claim-ul, cum a propus GPT.

### G2 rafinat (Zilele 11–18)

**Convenții:**
- Populația sunt componentele GT cu aria nativă de **cel puțin 50 px**. Evaluatorul OT elimină componentele prezise sub 50 px, deci sub acest prag detecția e oficial imposibilă.
- Binurile de arie: 50–256, 256–1024, 1024–4096 și peste 4096 px.
- t* este pragul care maximizează F1 pe pixel pe DEV. FP/cadru se fixează la valoarea baseline-ului.

| Diagnostic | Ce măsurăm | GO | SLAB | STOP |
|---|---|---|---|---|
| **D0: puterea statistică** | Numărul de ratări UEM D-D sub 1024 px pe DEV-real | ≥ 40 componente din ≥ 10 secvențe | 20–39: decidem pe DEV-synth, marcat „weak” | < 20 și recall pe obiecte mici ≥ 90%: nu avem ce recupera |
| **D1: Oracle-Resolution** | R_rec = fracția ratărilor mici recuperate de zoom exhaustiv z=2 la FP/cadru egal; Δrecall al selectorului-oracol la B = N_DD | R_rec ≥ 25% **și** Δ ≥ +8 pp, cu IC95 block-bootstrap > 0 | 10% ≤ R_rec < 25% | R_rec < 10% |
| **D2a: deriva pragului cu scara** | Câștigul calibrării-oracol izotonice pe binuri de τ față de un prag global | ≥ +2 pp mean F1 pe componente **sau** ≥ +5 pp recall pe obiecte mici, iar varianta potrivită pe synth păstrează ≥ 50% din câștig pe DEV-real | — | sub prag |
| **D2b: drift între scări** | Raportul FPR pe pixelii de drum inlier, la prag comun, între z ∈ {0.5, 1, 2} | > 2×: g devine obligatoriu în fuziune | — | ≤ 1.25×: înlocuirea fără calibrare e acceptabilă |
| **D2c: ranking** | AUROC pe binul cu τ minim după zoom maxim, comparat cu binul cu τ maxim | gol ≥ 0.05: Faza B devine candidat | — | — |

**Decizia din Ziua 18:**
- **A:** D1 GO și (D2a GO sau D2b > 2×). Metoda completă: τ-LR + VoI.
- **A′:** D1 GO, fără derivă de prag și fără drift. Doar alocarea rezoluției, cu fuziune prin înlocuire.
- **A-lite:** D1 SLAB. Bandă fixă + g, cu claim Pareto latență–calitate.
- **C:** D1 STOP și D2a GO. Articol despre calibrarea condiționată de scară.
- **D:** D1 STOP și D2a STOP. Articol diagnostic „Where do LR road-obstacle detectors fail?”, nivel workshop.

---

## Î2. Lista finală de 20 de articole, în ordinea de citire

Articolele 1–14 se citesc **până în Ziua 10**. Dintre ele, 9–14 decid noutatea și trebuie citite înainte de PREREG.

| # | Articol | ID |
|---|---|---|
| 1 | SegmentMeIfYouCan (NeurIPS D&B 2021) | `2104.14812` |
| 2 | Lost and Found (IROS 2016) | `1609.04653` |
| 3 | Likelihood Ratios for OOD (Ren et al., NeurIPS 2019) | `1906.02845` |
| 4 | Outlier Exposure (ICLR 2019) | `1812.04606` |
| 5 | DINOv2 | `2304.07193` |
| 6 | Mask2Former | `2112.01527` |
| 7 | RbA (ICCV 2023) | `2211.14293` |
| 8 | **UEM (IJCV 2025), articolul central** | `2409.06424` · DOI `10.1007/s11263-025-02509-0` |
| 9 | Shoeb et al., VISAPP 2025 | SciTePress 131267 [V: DOI-ul se copiază de pe pagină] |
| 10 | Holle et al., ULRE (ICCVW 2025, 2COOOL) | CVF OpenAccess [V: arXiv] |
| 11 | Lis et al., Perspective Aware Road Obstacle Detection | `2210.01779` |
| 12 | SAHI (ICIP 2022) | `2202.06934` |
| 13 | MagNet, Progressive Semantic Segmentation (CVPR 2021) | `2104.03778` [V] |
| 14 | SegBlocks (Verelst & Tuytelaars) | `2011.12025` [V] · IEEE Xplore 9744000 |
| 15 | Mask2Anomaly (ICCV 2023) | `2307.13316` |
| 16 | UNO (BMVC 2024) | `2402.15374` |
| 17 | PixOOD (ECCV 2024) | [V: arXiv] · `github.com/vojirt/pixood` |
| 18 | S2M (CVPR 2024) | `2311.16516` |
| 19 | DetSeg (ICCV 2025) | CVF OpenAccess `Zhu_Beyond_Pixel_Uncertainty_…` |
| 20 | SAFe (preprint, sept. 2026) | `2609.24204` |

**Ce s-a schimbat față de Runda 1:**
- **SAHI intră în listă** (lipsea la GPT). Este baseline-ul pe care orice recenzent îl cere pentru „slicing + upscaling”.
- **Rămân citări obligatorii, dar ies din cele 20:** Fishyscapes `1904.03215`, Lis Erasing `2012.13633`, OoDIS `2406.11835`, ISSU `2503.22309`, MaxLogit `1911.11132`, RPL `2211.14512`, EAM `2301.03407`, UGainS `2308.02046`, Cityscapes `1604.01685`, Guo et al. (calibrare) `1706.04599`.
- **Ies complet:** DINOv3, Depth Anything V2 și SAM 2.

---

## Î3. Split-uri, metrici și Forge

| Rol | Conținut | Regulă |
|---|---|---|
| **TRAIN** | Checkpoint-urile oficiale UEM D-D (înghețate) + Cityscapes train cu lipiri COCO consistente cu perspectiva (filtrul de clase al UEM) | Singurul loc unde se potrivesc cei ~7 parametri |
| **DEV-synth** | Cityscapes val + lipiri COCO cu instanțe disjuncte de TRAIN | Iterații nelimitate |
| **DEV-real** | L&F **train** (51 secvențe, 1036 cadre) | **Doar evaluare, niciun parametru potrivit pe el.** Fiecare configurație evaluată se adaugă la `n_configs`. Regimul se declară în articol |
| **SELECT** | OT val (30 imagini / 45 componente) + RA21 val (10 imagini / 16 componente) | Maximum 5 decizii, logate în `DECISIONS.md` |
| **HOLDOUT** | LaF-NoKnown + FS-L&F val, **raportate ca o singură familie** (provin ambele din L&F test). Suprapunerea se auditează în prealabil pe ID-uri de secvență | Criptat cu `age`, parola o are doar studentul. Maximum 3 accesări: #1 la G1, doar baseline și doar agregat; #2 finală, comparație pereche; #3 rezervă, doar pentru bug și cu decizie logată |
| **TEST** | Codabench, track-urile OT și AT | **2 trimiteri:** S1 = UEM D-D prin harness-ul nostru (Zilele 12–14); S2 = candidatul înghețat (în jurul Zilei 45) |

**Despre TEST mă despart de GPT**, care propune o singură rundă finală. Fără S1 nu avem mean F1 al baseline-ului calculat cu *harness-ul nostru* (cifra de 67.2 vine din alt pipeline). Iar problemele de format sau de server le-am descoperi abia în Ziua 45.

**Endpoint-uri:**
- **Primar:** Δ mean F1 pe componente pe OT test, candidat față de UEM D-D, calculat cu codul oficial SMIYC, la **B = N_DD** și cu latența p50 de cel mult 1.05× baseline.
- **Mecanism** (co-primar pentru claim-ul despre obiecte mici): Δrecall pe binurile sub 1024 px pe HOLDOUT, la FP/cadru fixat pe DEV, cu block-bootstrap pereche pe secvențe și IC95.
- **Non-inferioritate:** AUPR pe OT scade cu cel mult 1.0 pp, iar FP/cadru crește cu cel mult 0.1.
- **Secundare:** AUPR, FPR95, sIoU, PPV, curba recall–arie, Pareto la B ∈ {0.5, 0.75, 1.0}·N_DD, GFLOPs, numărul de parametri, ferestre/cadru, vârful de VRAM alocat și rezervat.
- **Praguri:** raportăm atât pragul oficial SMIYC, cât și pragul operațional fixat pe DEV.

**Latența** se măsoară cu `cuda.synchronize`, după 20 de iterații de încălzire, pe 200 de cadre. Baseline-ul și candidatul rulează intercalat (ABAB), cu mediana a 5 repetări. Timpul include estimarea lui τ, selecția ferestrelor și fuziunea.

**Schema Forge** (`src/roadobs/tracking.py`, deținut de Codex):
```python
wandb.init(project="roadobs-uem", entity=ENTITY_VERIFICAT_G0, job_type=stage,   # g0|g1|g2|exp|final
  group=prereg_id, name=f"{agent}-{task_id}-{sha[:7]}-s{seed}",
  tags=[f"agent:{agent}", f"split:{split}", f"plan:{plan}"],
  config=dict(git_sha=sha, git_dirty=False, ckpt_sha256=..., manifest_sha256=..., eval_sha=...,
              precision=..., budget_B=..., zooms=..., n_configs_so_far=..., seed=seed))
# summary obligatoriu: n_evaluated == n_manifest (assert), AP, FPR95, meanF1_comp, sIoU, PPV,
#   recall_bin{50_256,256_1k,1k_4k,4k+}, fp_per_frame, lat_p50, lat_p95, win_per_frame,
#   vram_peak_alloc, vram_peak_reserved
# wandb.Table per imagine: image_id, seq_id, n_windows, lat_ms + rânduri per componentă (area, tau, hit, sIoU)
```
Hărțile FP16 comprimate se salvează doar la `stage=final`.

---

## Î4. Matricea de roluri

**Principiul:** definirea datelor, calculul metricii și producerea metodei stau la trei agenți diferiți. De aceea preiau varianta lui GPT, în care manifestele aparțin lui Gemini, nu lui Codex.

| Agent | Deține exclusiv (scriere) | Livrabile | Review-uit de |
|---|---|---|---|
| **Claude Code** | `src/roadobs/inference/` (ferestre glisante, zoom, fuziune; **același cod rulează baseline-ul și metoda**), `src/roadobs/method/` (τ, g, VoI), `configs/method/` | Harness-ul în modul baseline identic cu repo-ul oficial; metoda A/A′ | **Gemini** (claim-uri, reproducere din checkout curat) |
| **Codex** | `eval/` (wrapper peste SMIYC fixat la un commit), `scripts/` (runner-ul de coadă, `holdout_eval.sh`, hook-uri), `tracking.py`, `profiling/` | G0, latență, VRAM, Forge, bootstrap | **Claude** (cod) + **Gemini** (a doua aprobare pentru orice diff în `eval/`) |
| **Gemini** | `protocol/` (PREREG, `splits.yaml`), `manifests/`, `baselines/official/` (UEM și RbA nemodificate, fixate la commit), `tests/audit/`, memo-urile de noutate | Reproducerea independentă la G1, taxonomia alarmelor false, auditul suprapunerilor | **Codex** (corectitudinea datelor) |
| **Studentul** | Merge pe `main`, parola HOLDOUT, trimiterile Codabench, contrasemnarea `DECISIONS.md`, documentația | Deciziile la gate-uri | — |

**Reguli de lucru:**
- Branch-urile se numesc `agent/<nume>/<task>`, iar fiecare agent are worktree-ul lui în `../wt-<nume>`.
- Datele și checkpoint-urile stau read-only în `/data/roadobs`.
- Orice diff în `eval/` declanșează automat reevaluarea ambelor metode.

**Comunicarea asincronă prin `coord/`:**
- `BOARD.md`: fiecare agent editează doar rândurile proprii.
- `HANDOFF/<data>-<agent>.md`: zilnic; orice număr citat are run ID și SHA.
- `REVIEWS/<branch>.md`: verdictele de review.
- `DECISIONS.md`: append-only.
- `COUNCIL/round-N-<agent>.md`: rundele de consiliu.

**Coada GPU unică (deținută de Codex):**
- Joburile se depun ca `queue/pending/<prio>-<ts>-<agent>-<task>.yaml`.
- Un singur runner, garantat prin `fcntl.flock(queue/.runner.lock)`, revendică joburile prin `os.rename` atomic în `running/`.
- Runner-ul scrie un heartbeat la 30 s. Un job fără heartbeat de peste 5 minute trece în `failed/`, cu cel mult un retry.
- Priorități: P0 pentru gate-uri, P1 pentru experimente, P2 pentru debug (fracție de memorie 0.2, maximum 20 de minute).
- Runner-ul refuză jobul dacă `git status` nu e curat sau dacă lipsește `prereg_id`.

---

## Î5. Checklist Zilele 1–18

### Zilele 1–3: G0 (conduce Codex, auditează Gemini)

- [ ] `nvidia-smi -q` stabilește dacă vGPU-ul e time-sliced sau MIG-backed. Rulăm un benchmark matmul și un forward UEM fix de 200 de ori pentru p50/p95. Dacă p95/p50 > 1.3, protocolul ABAB devine obligatoriu.
- [ ] Mediul: încercăm întâi replica exactă a autorilor (torch 2.2/cu118; ar trebui să ruleze pe driverul 13.2 cu sm_90, se verifică). Operatorii custom se compilează cu `TORCH_CUDA_ARCH_LIST=9.0` și se testează numeric față de referință (max|Δ| < 1e-4).
- [ ] `git` instalat, worktree-uri create, hook-uri SHA256 active pe `eval/` și `manifests/`.
- [ ] Runner-ul: 3 joburi trimise simultan rulează serial, iar un job omorât ajunge corect în `failed/`.
- [ ] Forge: un run cu un scalar și un artefact apare în proiect, confirmat de student.
- [ ] Manifestele sunt comise, HOLDOUT e criptat, iar suprapunerea FS-val ↔ NoKnown e auditată.
- [ ] Evaluatorul SMIYC e validat: GT folosit ca predicție dă AP = 100, iar zgomotul dă AP ≈ prevalența.

**G0 GO:** totul bifat până în Ziua 3, cu slack până în Ziua 5. Dacă stack-ul UEM e încă blocat în Ziua 5, trecem pe RbA.

### Zilele 4–10: G1

- [ ] UEM D-D în FP32, batch 1, pe Road Anomaly (public, 60 de imagini), comparat cu 90.94 AP / 8.03 FPR95.
- [ ] FS-L&F val prin `holdout_eval.sh`, doar agregat (accesarea #1), comparat cu 72.83 / 2.60.
- [ ] OT val se folosește doar ca test de format.
- [ ] **Toleranțe:**
  - |Δ| ≤ 0.5 pp: **PASS**.
  - Până la 1.5 AP și 1.0 FPR95: **PASS după investigație**, maximum 2 zile (precizie, resize, ferestre, void).
  - Peste aceste valori: **FAIL**. Trecem pe RbA, cu aceleași toleranțe față de cifrele publicate, verdict până în Ziua 14.
- [ ] Harness-ul nostru în modul baseline coincide cu repo-ul oficial: max|Δscore| ≤ 1e-3 pe 20 de imagini și |ΔAP| ≤ 0.1. Verifică Gemini, din checkout curat.
- [ ] Profilul: N_DD, p50/p95 și vârful de VRAM, care trebuie să rămână ≤ 13.5 GiB. Altfel trecem pe BF16, cu test de paritate (|ΔAP| ≤ 0.3) și aceeași precizie pentru ambele metode.
- [ ] **Ziua 8:** memo-ul de noutate al lui Gemini pe articolele #9–#14. Dacă un precedent face deja calibrare pe scară sau zoom selectiv în cadru LR, restrângem claim-ul înainte de PREREG.
- [ ] **Zilele 11–13:** trimiterea S1 pe Codabench. Așteptat: 94.40 ± 1.0 AP pe OT.

### Zilele 11–18: G2

- [ ] **Zilele 11–12:** D0 și auditul stratificat. Taxonomia a 200 de alarme false o face Gemini, iar studentul verifică 50 dintre ele. Servește doar pentru discuție, nu ca pilon.
- [ ] **Zilele 12–15:** D1, cu zoom exhaustiv z ∈ {1.5, 2} și selector-oracol la B = N_DD.
- [ ] **Zilele 13–16:** D2a/b/c. g și σ(τ) se potrivesc pe DEV-synth, iar transferul se testează pe DEV-real.
- [ ] **Ziua 17:** `PREREG.md` comis, cu hash-ul în `DECISIONS.md`. Fixează endpoint-urile, bugetele, binurile, marjele, ablațiile și limitele: cel mult 20 de configurații pe DEV-real și cel mult 5 decizii pe SELECT.
- [ ] **Ziua 18:** decizia A / A′ / A-lite / C / D, contrasemnată de student. Faza B rămâne blocată până la G3 (Ziua 35).

---

**Trei decizii pe care le cer studentului înainte de Ziua 1:**
1. Folosim L&F train ca DEV-real, doar pentru evaluare, cu regimul declarat în articol? Alternativa lui GPT, cu întreaga familie L&F exclusă, ne lasă fără obstacole reale pentru G2.
2. Aprobi cele două trimiteri Codabench (S1 cu baseline-ul, S2 cu rezultatul final)?
3. ID-urile marcate [V] trebuie deschise manual pe arXiv sau CVF.
