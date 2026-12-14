> **Notă:** nu am avut acces la căutarea web în această sesiune (permisiunea a fost refuzată). Toate verificările bibliografice de mai jos sunt făcute din memorie, cu cunoștințe până în iunie 2026. Ce nu pot confirma este marcat **[NEVERIFICAT]** și trebuie deschis manual pe arXiv sau pe CVF înainte să intre în documentație.

---

## TL;DR: verdictul Reviewer #2 pe propunerea actuală

- **Scor estimat în forma actuală: Reject (2/6).** Propunerea lipește trei modele pre-antrenate (DINOv3, Depth Anything V2, SAM 2). Fiecare a fost deja folosit în acest context. Nu există o ipoteză unificatoare. Comparația cu SOTA ar fi inechitabilă: backbone mai mare, două modele de fundație în plus, mai mult compute. Câștigul nu poate fi atribuit vreunei componente.
- **UEM rămâne ancora corectă**, cu două condiții: un gate de reproducere în ziua 10 și un fallback pe RbA.
- **Pilonul 3 (SAM) este deja publicat**, inclusiv de autorii UEM. Îl tăiem.
- **Pilonul 1 are o eroare de raționament.** Pe RO21 și pe L&F evaluarea se face deja doar pe carosabil, deci masca ROI nu poate scădea FPR. În plus, schimbarea backbone-ului cere reantrenarea segmentatorului closed-set, cea mai scumpă piesă din tot pipeline-ul.
- **Pilonul 2 are SNR ≈ 1 exact în regimul țintă** (obstacole mici și îndepărtate). Este reinventarea monoculară a testului geometric stereo din articolul LostAndFound (2016).
- **Reformularea propusă are un singur principiu:** un raport de verosimilitate condiționat de scara metrică (perspectivă), adică `Λ(x,ρ) = Λ(x|ρ)·Λ(ρ)`, plus rezoluție adaptivă ghidată de aceeași variabilă ρ. Adâncimea monoculară devine doar o sursă globală și robustă pentru ρ (un plan cu 3 parametri), nu un semnal per pixel.
- **Țintă realistă:** un workshop CVPR 2027 (SAIAD/VAND) sau IROS 2027. Conferința principală (ICCV) are șanse mici în 60 de zile. Verificați termenele exacte.

---

## 0. Semnale roșii înainte de ziua 1

1. **„H200-17C" nu este un H200 întreg.** Este un profil vGPU, aproximativ 1/8 dintr-un H200 de 141 GB. Rulați `nvidia-smi -q | grep -iE "mig|virtualization|vgpu"`:
   - **Dacă e MIG:** aveți ~1/7 din SM-uri și din lățimea de bandă. Throughput-ul de antrenare e mai aproape de un GPU de consum decât de un H200.
   - **Dacă e time-sliced:** aveți toate SM-urile, dar le împărțiți cu alți utilizatori, deci latența variază.
   - **Consecința:** FPS-ul măsurat aici **nu se poate compara** cu FPS-ul din articole (A100/3090/V100). Raportați latența relativă față de baseline pe același hardware, plus GFLOPs și numărul de parametri. Nu revendicați „real-time".
   - Între 17.4 GB total și 14.6 GB liberi lipsesc ~2.8 GB. Aflați cine îi ocupă. Dacă GPU-ul e partajat, rulările lungi vor cădea cu OOM.
2. **CUDA 13.2 este versiunea driverului, nu a toolkit-ului vostru.** Stack-ul UEM/RbA folosește aproape sigur detectron2 + Mask2Former, cu kernel CUDA custom (MSDeformAttn).
   - Compilați cu un toolkit care se potrivește cu versiunea CUDA a wheel-ului PyTorch (de exemplu `cuda-toolkit` din conda, fixat la aceeași versiune) și cu `TORCH_CUDA_ARCH_LIST="9.0"`.
   - Nu folosiți `nvcc` 13.2 de sistem cu un torch compilat pentru cu12x.
   - Bugetați 2–3 zile doar pentru asta.
3. **Discul se va umple.** O hartă de scor fp32 la 1024×2048 are ~8 MB. ~1000 de imagini din L&F-noKnown × 50 de rulări ≈ 400 GB, iar voi aveți 245 GB. Salvați hărți fp16 comprimate doar pentru rulările finale. În rest, salvați doar metrici per imagine.
4. **DINOv3 ViT-7B este exclus.** Doar greutățile au ~13.4 GB în bf16. Opțiunile realiste sunt variantele distilate ViT-L/16 sau ViT-H+/16.
5. **Politica de utilizare a AI la conferință.** Cod scris 100% de agenți este acceptabil dacă e declarat. Responsabilitatea pentru corectitudine rămâne a autorilor. Verificați politica venue-ului țintă.

---

## 1. Auditul articolului central

Regula de selecție: **nu acceptăm ca ancoră nimic fără cod public, checkpoint-uri și numere reproductibile în ≤10 zile pe acest hardware.**

| Candidat | Cod / checkpoint-uri | Cost de antrenare pe 17 GB | Viteză de reproducere | Se poate extinde principial? | Verdict |
|---|---|---|---|---|---|
| **UEM** (2409.06424) | Repo declarat public [NEVERIFICAT: verificați că include scripturi de antrenare, nu doar inferență] | **Mic.** Modul ușor peste un segmentator mask-based înghețat | 1–2 săptămâni (stack detectron2) | **Da.** Raportul de verosimilitate e un cadru probabilistic: dovezi noi intră ca termeni log-LR, cu justificare Neyman–Pearson | **Ancoră, condiționată de gate-ul G1** |
| **RbA** (2211.14293) | Public, cu checkpoint-uri, aceiași autori | Mic (fine-tuning parțial) | Cel mai rapid | Slab. Scorul („respins de toate clasele") e euristic | **Fallback** dacă UEM nu se reproduce |
| **Mask2Anomaly** (2307.13316) | Public | Mediu-mare (antrenare M2F completă, contrastivă, cu rafinare) | Lent | Arhitectural, nu probabilistic | Doar baseline |
| **S2M** (2311.16516) | Public [NEVERIFICAT] | Mediu (SAM ViT-H) | Mediu | Nu. Nucleul e un pipeline SAM, deja ocupat de lucrări publicate | Baseline pentru metricile pe componente |
| **UNO** (2402.15374) | [NEVERIFICAT] | Mare (antrenare K+2 a modelului complet) | Lent | Moderat | Baseline numeric puternic |
| **EoMT + OoD** | EoMT e doar segmentare closed-set. **Nu există o metodă OoD oficială** | Ar trebui construită de la zero | Imposibil în 60 de zile | — | **Nu e ancoră.** Cel mult backbone |
| **DetSeg (ICCV 2025)** | Fără ID arXiv în brief. **[NEVERIFICAT, posibil halucinat]** | ? | ? | ? | **Exclus** până la verificare |
| **SAFe (2609.24204)** | ID din septembrie 2026, după data mea de cunoștințe. **[NEVERIFICAT]** | ? | ? | ? | **Exclus** până deschideți PDF-ul |

**De ce UEM.** Segmentatorul înghețat face două lucruri bune. Antrenarea e ieftină, iar orice câștig se poate atribui contribuției voastre. Formularea ca raport de verosimilitate e singurul loc în care putem adăuga dovezi într-un mod matematic justificat.

**Riscul major de noutate.** Grupul autorilor (Nayal, Shoeb, Güney) extinde UEM exact în direcțiile pilonilor 1 și 3:
- *„Segment-Level Road Obstacle Detection Using Visual Foundation Model Priors and Likelihood Ratios"* (Shoeb, Nayal, …, Güney, VISAPP 2025, ID arXiv [NEVERIFICAT]);
- *„Have We Ever Encountered This Before?"* (Shoeb et al., WACV 2024): dimensiunea temporală.

Ei sunt și recenzenții probabili.

**Gate G1 (ziua 10):**
1. Reproducerea din checkpoint-urile publicate pe FS L&F val, RO21 val și L&F-noKnown, cu toleranță pre-declarată (de exemplu ±1.5 AP și ±1 pp FPR95).
2. Reantrenarea modulului UEM cu 3 seeds.
3. Dacă eșuează, trecem la RbA fără discuție.

---

## 2. Critica pilonilor

### Pilonul 1: DINOv3 + ROI de drum la rezoluție înaltă. **Verdict: inginerie, nu contribuție, plus o eroare logică.**

- **Eroarea logică.** În RoadObstacle21 și L&F-noKnown, pixelii din afara carosabilului sunt *void*, deci nu se evaluează. Restrângerea la ROI **nu poate reduce FPR-ul la nivel de pixel** pe aceste seturi. Pe RoadAnomaly21 anomaliile pot fi în afara drumului, deci ROI-ul *strică* rezultatele. Ar rezulta un design diferit pe fiecare dataset, iar recenzentul va scrie „dataset-specific engineering".
- **Masca taie exact obstacolul.** Segmentatorul closed-set, prin definiție, nu etichetează obstacolul ca „road". ROI-ul are deci o gaură fix acolo unde e ținta. Corecția: `fill_holes(close(road))` sau înfășurătoarea convexă pe fiecare rând de pixeli, adică exact cum e definit ROI-ul în ground truth.
- **Costul ascuns al backbone-ului.** UEM presupune un segmentator antrenat pe Cityscapes și înghețat.
  - Cu DINOv3 trebuie antrenat de la zero un M2F sau EoMT pe Cityscapes. Din câte știu, nu există checkpoint public [NEVERIFICAT].
  - Pe un slice vGPU asta înseamnă zile sau săptămâni.
  - Rezultatul ar fi confundat: câștigul se atribuie backbone-ului, nu vouă. Baseline-ul obligatoriu ar fi „UEM + DINOv3, fără contribuția voastră".
- **Problema de rezoluție e reală, dar soluția generică e deja publicată.**
  - Cu patch 16, un obstacol de 0.1% din 1024×2048 are ~46×46 px, adică ~3×3 tokeni. Obstacolele îndepărtate din RO21 au 10–20 px, sub un token.
  - Tiling-ul uniform este SAHI (2022), iar zoom-ul este TTA multi-scală. Recenzentul va cere comparație la **FLOPs egale** cu ambele.
- **Lucrări anterioare de citat obligatoriu:**
  - Lis et al., *Perspective Aware Road Obstacle Detection* (RA-L 2023): folosesc deja perspectiva pentru scara obstacolelor.
  - Lis et al., *Detecting Road Obstacles by Erasing Them* (TPAMI): folosesc deja regiunea de drum.

### Pilonul 2: adâncime monoculară + reziduu față de plan. **Verdict: semnalul e cel mai slab fizic exact unde aveți nevoie de el.**

- **Analiza SNR.** Fie camera la înălțimea H ≈ 1.2–1.5 m și un obstacol de înălțime h la distanța Z. La rândul de imagine al vârfului obstacolului, drumul din spate se află la `Z' = Z·H/(H−h)`. Contrastul relativ de adâncime este deci `≈ h/H`, adică **7–15%** pentru h = 10–20 cm, și scade la 0 la linia de contact cu drumul.
  - Depth Anything V2 rulează implicit la ~518 px pe latura scurtă. Un obstacol de 12 px într-o imagine de 2048 px ajunge la ~3 px și e netezit.
  - În regimul „tiny" semnalul geometric e comparabil cu zgomotul sau mai mic.
- **Obstacolele plate** (scânduri, cartoane, folii) sunt obstacole legitime în L&F și RO21. Termenul geometric le *suprimă*, deci pierdeți detecții corecte ca să câștigați FPR.
- **Nu știți încă unde sunt alarmele false.**
  - Pe RO21, metodele de top au deja FPR95 sub 1%. Marja la nivel de pixel e minusculă.
  - Ipoteza că alarmele false vin din marcaje și umbre e **netestată**. Ele pot fi la fel de bine pe marginile obstacolelor sau pe obiecte inlier rare.
  - Faceți întâi o **taxonomie a alarmelor false**. Dacă marcajele și umbrele adună sub ~20% din masa de FP, pilonul moare.
- **Recenzentul va spune:** „aceasta este metoda stereo de testare a ipotezelor planare din articolul LostAndFound (Pinggera et al., 2016), cu o adâncime mai proastă".
- **Partea salvabilă și elegantă.** Pentru o suprafață plană, `1/Z` este afin în coordonatele imaginii (u, v). Disparitatea afin-invariantă `d = s/Z + t` rămâne deci afină în (u, v). Un **fit global de plan cu 3 parametri**, agregat peste ~10⁵ pixeli de drum, este robust chiar dacă adâncimea per pixel e zgomotoasă. **Folosiți adâncimea monoculară pentru geometria globală, nu pentru reziduul per pixel.**
- **Experiment-oracol ieftin.** Dacă pachetul L&F include disparitate stereo (verificați), rulați reziduul geometric cu ea ca limită superioară. Dacă nici stereo nu ajută pe obstacolele „tiny", monocularul nu are cum.

### Pilonul 3: rafinare cu SAM 2. **Verdict: deja publicat.**

- Lucrări care fac deja asta:
  - **UGainS** (Nekrasov et al., GCPR 2023): SAM promptat cu puncte de incertitudine;
  - **S2M** (CVPR 2024): box-uri extrase din harta de anomalie, date ca prompt lui SAM;
  - **Shoeb et al. (VISAPP 2025)**: raport de verosimilitate la nivel de segment, cu priori de la modele de fundație. Combinația UEM + SAM *este* articolul lor.
- SAM crește sIoU, dar măștile halucinate scad PPV.
- **Componenta temporală:** verificați dacă regulile benchmark-ului permit folosirea cadrelor vecine din setul de test. Direcția e oricum atinsă de lucrarea WACV 2024 a aceluiași grup.

### Corecție la brief: VRAM-ul nu este problema reală

Greutățile în bf16, estimativ:

| Model | Greutăți bf16 |
|---|---|
| DINOv3-L | ~0.6 GB |
| Depth Anything V2-L | ~0.7 GB |
| SAM 2-L | ~0.45 GB |
| Mask2Former Swin-L | ~0.45 GB |

Cu inferență secvențială totul încape. Problemele reale sunt altele:
- **latența**: 4 treceri forward prin modele mari;
- **complexitatea** pipeline-ului;
- **comparația inechitabilă**: DA V2 și SAM 2 vin cu zeci de milioane de imagini și, respectiv, SA-1B/SA-V în spate. Leaderboard-ul SMIYC marchează datele suplimentare, deci ați concura în altă categorie.

### Reformularea unificată: Perspective-Conditioned Likelihood Ratio (PC-LR)

**Principiul.** Aspectul unui obstacol, și al drumului din jurul lui, depinde de distanța metrică. Un singur raport de verosimilitate necondiționat, cu un singur prag, este suboptim când densitățile pe clasă variază cu scara. Condiționăm deci **atât decizia (LR), cât și percepția (rezoluția)** de aceeași variabilă observabilă ρ.

```
ρ(u,v) = metri/pixel la (u,v);  drum plan + pinhole:  ρ ∝ Z ∝ 1/(v − v_h)

Λ(x, ρ) = p(x, ρ | O) / p(x, ρ | I)
        = [ p(x | O, ρ) / p(x | I, ρ) ] · [ p(ρ | O) / p(ρ | I) ]
log Λ   =        s(x ; ρ)                 +          π(ρ)
          (LR condiționat de scară)          (prior de perspectivă)
```

**Justificarea teoretică.**
- ρ este observat, deci, din lema Neyman–Pearson, testul cel mai puternic pe perechea (x, ρ) este pragul pe Λ(x, ρ). Descompunerea de mai sus este exactă.
- Scorul UEM necondiționat aproximează un raport de *mixturi* peste ρ. Rezultă **dominanța ROC** (deci implicații directe pentru AUROC și FPR95; pentru AP câștigul nu e strict garantat).
- Rezultatul rămâne valabil și pentru un ρ̂ estimat cu zgomot, fiindcă ρ̂ este tot o variabilă observată.
- Câștigul empiric există doar dacă trăsăturile UEM *nu* modelează deja dependența de scară. Asta e o ipoteză testabilă.

**Componentele:**
- **C1, raport de densități condiționat de scară.** Condiționare FiLM a capetelor de densitate UEM pe `log ρ`.
  - Antrenare cu obiecte COCO lipite **consistent cu perspectiva**: înălțimea metrică se eșantionează dintr-un prior, iar înălțimea în pixeli este `f·h/Z`, calculată din plan.
  - Câteva mii de parametri în plus, segmentatorul rămâne înghețat.
- **C2, priorul π(ρ).** Atenție: învățat din lipiri sintetice, el reflectă distribuția lipirilor, nu realitatea. Ablația cu `π ≡ 0` este obligatorie.
- **C3, rezoluție adaptivă ghidată de ρ.** Zoom doar pe banda de drum unde amprenta așteptată a obstacolului e sub k tokeni. Fuziunea scorurilor între nivelurile de zoom este legitimă *tocmai pentru că* C1 face scorurile comparabile între scări. Asta leagă totul într-un singur principiu, nu în două trucuri separate.
- **Estimarea lui ρ.** Plan global (3 grade de libertate) dintr-un model metric de adâncime monoculară (Depth Pro, UniDepth sau DA V2 Metric), sau din calibrarea camerei.
  - Disparitatea afin-invariantă singură nu identifică orizontul, din cauza shift-ului t.
  - **Ablație-cheie:** proxy-ul doar pe rândul de imagine, `ρ ∝ 1/(v − v_h)`, fără nicio rețea de adâncime. Dacă dă același câștig, simplificați. Ambele rezultate sunt publicabile.

**Predicții falsificabile** (le scrieți în PREREG.md înainte de experimente):
1. Câștigul e concentrat pe binurile „tiny" și pe distanțe mari. Zero câștig pe obstacolele mari.
2. TTA multi-scală uniformă și SAHI, la FLOPs egale, sunt sub C3.
3. Proxy-ul pe rânduri merge aproape la fel de bine pe L&F (cameră fixă) și mai slab pe RO21 (camere și pitch variate).
4. C1 fără C3 reduce alarmele false la distanță mare.

**Baseline-uri și ablații obligatorii:**
- UEM original;
- UEM + TTA la FLOPs egale;
- UEM + SAHI;
- C1 / C2 / C3 izolat;
- proxy-ul pe rânduri;
- zgomot injectat în ρ.

**Riscuri:**
- Citiți Lis et al. (RA-L 2023) **în săptămâna 1**. Dacă deja condiționează scorul de perspectivă, restrângem claim-ul la „în cadrul LR mask-based + rezoluție adaptivă".
- **Fallback publicabil:** un studiu diagnostic stratificat pe scară, *„Where do likelihood-ratio road obstacle detectors fail?"*, de nivel workshop chiar cu rezultate negative.

---

## 3. Benchmark-uri și riscul de overfitting

Cifrele de mai jos sunt aproximative; verificați-le în paginile oficiale.

| Set | Dimensiune | Etichete | Capcane |
|---|---|---|---|
| RoadAnomaly21 | ~100 test / 10 val | test ascuns | Anomalii oriunde în imagine, rezoluții variate. ROI-ul de drum nu se aplică |
| RoadObstacle21 | ~327 test / ~30 val | test ascuns; evaluare doar pe carosabil | **Pixel-level aproape saturat** (AP > 90 și FPR95 < 1% pentru top). Marja reală e la nivel de componentă (sIoU, PPV, F1) |
| L&F-noKnown | ~1043 | **publice** | Test de facto public, deci ușor de „tunat". Cadrele consecutive sunt corelate |
| FS L&F | ~100 val / ~275 test | test ascuns | Derivat tot din L&F test, deci **probabil suprapus cu L&F-noKnown**: verificați prin ID-uri de secvență. Testul cere, din câte știu, trimiterea codului |

**Capcane critice:**
1. **Breakdown-ul pe arie nu se poate calcula pe testele ascunse.** Claim-ul despre obstacole „tiny" se va sprijini doar pe seturi publice. Recenzentul va observa.
2. **Biasul de selecție este cantitativ, nu doar teoretic.**
   - Pentru N configurații cu zgomot gaussian σ, `E[max] ≈ μ + ~2.2σ` la N = 50.
   - Dacă bootstrap-ul pe ~30 de imagini dă σ_F1 ≈ 2–3 pp, agenții vor „găsi" +4–6 pp de **zgomot pur**.
3. **Cadrele corelate.** Folosiți block-bootstrap pe secvențe, nu pe imagini.
4. **Outlier exposure cu COCO** conține clase prezente în test. Comparați doar în aceeași categorie a leaderboard-ului.
5. **Metricile pe componente** se calculează exclusiv cu codul oficial SMIYC, fixat la un commit. Nu se reimplementează de agenți.

**Protocolul de split-uri:**

| Rol | Conținut | Regulă de acces |
|---|---|---|
| TRAIN | Cityscapes train + lipiri COCO | liber |
| DEV | L&F *train* (scene disjuncte de test, de verificat; se declară în articol) + Cityscapes val cu lipiri | liber, toate iterațiile agenților |
| SELECT | RO21 val + RA21 val | ≤ 5 decizii, fiecare logată în `DECISIONS.md` |
| HOLDOUT | L&F-noKnown + FS L&F val | **criptat (age/gpg), parola doar la student**, ≤ 3 accesări logate |
| TEST | serverul SMIYC | ≤ 2 trimiteri: reproducerea baseline-ului și rezultatul final |

Pe lângă split-uri:
- Raportați numărul total de configurații încercate.
- Rulați 3 seeds și raportați intervale de încredere bootstrap pentru diferențele pereche față de baseline.

---

## 4. Auditul listei de articole

**Erori factuale în listă:**

| Intrare | Problema |
|---|---|
| Mask2Former `2112.10764` | **ID greșit.** Acela e *Mask2Former for Video Instance Segmentation*. Corect: `2112.01527` |
| Fishyscapes `1904.08639` | Probabil greșit. Eu îl știu ca `1904.03215` (de verificat) |
| AnomalyDINO `2405.14529` | **Domeniu greșit:** detecție few-shot de anomalii industriale (MVTec/VisA), nu scene rutiere |
| SAFe `2609.24204`, DetSeg, ISSU `2503.22309` | [NEVERIFICAT]. Rămân în afara listei până le deschideți |
| EoMT, SAM 2, OoDIS | Irelevante pentru reformulare. Le scoatem |

**Lista finală propusă de 20** (ID-urile marcate „?" se verifică la lectură):

| Cluster | Articole |
|---|---|
| A. Fundamente (4) | Mask2Former `2112.01527`; DINOv2 `2304.07193`; DINOv3 `2508.10104`; Depth Anything V2 `2406.09414` |
| B. Benchmark-uri (3) | LostAndFound `1609.04653`; Fishyscapes `1904.03215`?; SegmentMeIfYouCan `2104.14812` |
| C. Principii OoD (3) | Outlier Exposure `1812.04606`; **Likelihood Ratios for OOD** (Ren et al., NeurIPS 2019) `1906.02845`, ancora teoretică a raportului de verosimilitate; MaxLogit `1911.11132` |
| D. Segmentare OoD (6) | RPL `2211.14512`; RbA `2211.14293`; Mask2Anomaly `2307.13316`; EAM `2301.03407`; UNO `2402.15374`; S2M `2311.16516` |
| E. Ancora + concurenții direcți (4) | **UEM** `2409.06424` (central); **Lis, Perspective-Aware** `2210.01779`; **Lis, Erasing Obstacles** `2012.13633`; **Shoeb et al., VISAPP 2025** (ID ?) |

**Citări suplimentare pentru articol** (nu intră în cele 20 documentate):
- UGainS `2308.02046`;
- PixOOD (ECCV 2024, folosește trăsături DINOv2);
- PEBAL `2111.12264`;
- DenseHybrid `2207.02606`;
- Meta-OoD `2012.06575`;
- Maskomaly `2305.16972`;
- JSRNet / DaCUP (Vojíř);
- SAHI `2202.06934`;
- Depth Pro `2410.02073`;
- Cityscapes `1604.01685`;
- Shoeb et al. WACV 2024.

---

## 5. Protocolul de colaborare între cei 3 agenți

**Structura repo-ului** (git local, cu remote privat opțional, și **un git worktree per agent**):

```
roadobs/
  AGENTS.md                 # sursa unică de reguli; CLAUDE.md și GEMINI.md sunt symlink-uri spre el
  coord/
    PLAN.md  PREREG.md  DECISIONS.md (append-only)  HOLDOUT_LOG.md
    BOARD.md                # task-uri: id | owner | status | branch | claimed_at
    HANDOFF/YYYY-MM-DD-<agent>.md
    REVIEWS/<branch>.md     # verdictul reviewer-ului încrucișat
    COUNCIL/round-N-<agent>.md
  third_party/              # submodule read-only: UEM@sha, RbA@sha, smiyc-eval@sha
  manifests/*.sha256        # liste de fișiere pe fiecare split + checksum
  src/ configs/ scripts/ tests/
  results/                  # GENERAT automat din Forge, niciodată editat de mână
```

**Roluri fixe și review încrucișat.** Cine produce un rezultat nu îl verifică niciodată el însuși.

| Agent | Rol | Deține exclusiv |
|---|---|---|
| Claude Code | R1: metoda (C1–C3, antrenarea modulului, integrarea) | `src/method/` |
| Codex | R2: steward pentru evaluare, date și infrastructură (wrapper peste codul oficial SMIYC, manifeste, coada GPU, hook-uri) | `eval/`, `manifests/`, `scripts/` |
| Antigravity/Gemini | R3: reproducerea baseline-urilor (UEM, RbA, S2M), red-team, verificarea fiecărui claim pornind de la un checkout curat | `baselines/`, `tests/audit/` |

Review-ul se face în cerc: Claude → Codex → Gemini → Claude. **Doar studentul face merge pe `main`.**

**GPU-ul: o singură coadă, fără excepții.**
- Toate joburile trec prin `task-spooler` (`tsp -S 1`), apelat de `scripts/gpu_submit.sh <task_id> <cmd>`.
- Wrapper-ul refuză rularea dacă `git status --porcelain` nu e gol.
- Joburile de debug folosesc `torch.cuda.set_per_process_memory_fraction(0.2)`.
- Setați `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- Dataloader-ul folosește cel mult 8 workeri.

**Reguli anti-reward-hacking** (scrise în `AGENTS.md`):
1. `eval/`, `manifests/` și `third_party/smiyc-eval` sunt imuabile. Un hook pre-commit verifică SHA256 și respinge orice diff venit din altă ramură decât cea a lui R2.
2. **Evaluarea verifică `n_evaluated == len(manifest)`.** Agenții nu au voie să prindă excepții ca să sară peste imaginile „grele". Este cel mai frecvent mod prin care un agent își umflă metricile fără să-și dea seama.
3. Etichetele HOLDOUT nu sunt accesibile agenților. Doar studentul rulează `scripts/holdout_eval.sh`, care scrie automat în `HOLDOUT_LOG.md`.
4. Orice număr din HANDOFF sau din articol citează **run ID + git SHA + hash de config**. `results/` se generează prin script din API-ul Forge.
5. Un claim de îmbunătățire devine „verified" doar după ce R3 îl reproduce dintr-un checkout curat, cu 3 seeds.
6. Aceeași configurație pe toate benchmark-urile. Pragurile nu se tunează pe TEST sau HOLDOUT.
7. Pachetele noi intră doar prin lockfile (`uv.lock` sau `environment.yml`).
8. Rezultatele negative se loghează și ele, cu tag-ul `negative`.

**Integrarea cu Forge (SDK `wandb`)**, în `src/utils/tracking.py`, cu assert-uri obligatorii:

```python
run = wandb.init(project="roadobs-pclr", entity=ENTITY, job_type=job_type,
                 group=exp_id, name=f"{agent}-{task_id}-{sha[:7]}-s{seed}",
                 tags=[f"agent:{agent}", f"stage:{stage}", f"split:{split}"],
                 config={**cfg, "git_sha": sha, "git_dirty": False,
                         "data_manifest_sha256": man_sha,
                         "eval_code_sha": eval_sha, "seed": seed})
```

- Metricile per imagine se loghează ca `wandb.Table`; bootstrap-ul se face offline din ele.
- Cheia API stă doar în `~/.netrc` (chmod 600). Setați `WANDB_BASE_URL` doar dacă Forge cere un host dedicat.
- Agenții nu au voie să afișeze variabilele de mediu.

**Ritmul de lucru:**
- **Zilnic:** fiecare agent scrie un HANDOFF (ce a făcut, run ID-uri, blocaje, ce urmează). Studentul citește 15 minute și face merge-urile.
- **Săptămânal:** o rundă de Council, în care fiecare agent critică munca celorlalți.
- **Dezacordurile se rezolvă prin experiment, nu prin dezbatere:** cine propune ceva scrie un test de falsificare de cel mult o zi.

---

## 6. Planul pe 60 de zile, cu gate-uri

| Zile | Livrabil | Gate |
|---|---|---|
| 1–3 | Mediu fixat, caracterizarea GPU (MIG? TFLOPS măsurate), date, codul oficial de evaluare, smoke test | **G0:** stack funcțional |
| 4–10 | Reproducerea UEM și RbA din checkpoint-uri, apoi reantrenarea UEM cu 3 seeds | **G1:** în toleranță, altfel fallback pe RbA |
| 11–16 | Diagnostic: erori stratificate pe arie și distanță, **oracle-zoom**, taxonomia alarmelor false, oracolul stereo. PREREG.md comis | **G2:** direcția aleasă pe baza datelor |
| 17–38 | C1 → C3, ablații pe DEV, decizii pe SELECT | **G3 (ziua 35):** efectul pre-declarat, cu IC disjuncte. Altfel pivot la articolul diagnostic |
| 39–45 | Cod înghețat, rulări finale, HOLDOUT, trimitere SMIYC | **G4:** cod înghețat |
| 46–60 | Figuri, tabele, pachet de reproductibilitate, buffer | — |

## 7. De verificat manual imediat

1. Existența și codul pentru DetSeg, SAFe și ISSU.
2. Venue-ul UEM (IJCV 2025?) și conținutul repo-ului său.
3. ID-urile pentru Fishyscapes, Shoeb VISAPP 2025 și PixOOD.
4. Suprapunerea FS L&F val ↔ L&F-noKnown și disjuncția scenelor L&F train/test.
5. Regulile SMIYC privind frecvența trimiterilor și folosirea cadrelor vecine.
6. Dacă L&F oferă disparitate stereo.
7. Dacă vGPU-ul e MIG sau time-sliced.
8. Ce propune exact Lis et al. (RA-L 2023). De aici depinde cât de mare poate fi claim-ul de noutate.
