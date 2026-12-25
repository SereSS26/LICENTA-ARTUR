# PREREG_V2.md — Master Pre-Registration pentru Campania Multi-Articol SOTA (Plan V2)

- **Ratificat prin:** `DEC-008` (2026-12-23 · Consens 3/3: GPT-6.3-Astra ULTRA + Claude Opus Extra High + Gemini Neon Extra High · Aprobat de Artur conform indicației profesorului coordonator).
- **Obiectiv:** atingerea celor mai bune rezultate concrete pe detectarea și segmentarea obstacolelor mici rutiere prin combinarea complementară a mai multor articole SOTA (`UEM D-D` IJCV 2025 + `FlowCLAS` WACV 2026 + `S2M / SAM 2.1` CVPR 2024 + `RbA` ICCV 2023 opțional) + module proprii antrenabile pe GPU, cu evaluare 100% locală prin `eval/smiyc_wrapper.py` (înghețat `cf71407d…`) și logare pe CoreWeave Forge (`arturseres26-upt/roadobs-uem`).
- **Termen înghețare metodă (FREEZE):** **31 Ianuarie 2027**. **Evaluare `FINAL` (`HOLDOUT` + `SOS`):** **1–14 Februarie 2027**.

---

## 1. Split-uri, Bugete & Politica de Contaminare

| Split | Rol | Regim | Reguli & Limite |
| :--- | :--- | :--- | :--- |
| **`TRAIN`** (`Cityscapes train` 2.975 + `COCO` cu blending 50–256 px + cadre negative reale) | Antrenare & calibrare module (`TRAIN-FIT 80% / TRAIN-VAL 10% / TRAIN-CAL 10%`) | `EXPLORE` | Iterații nelimitate; disjuncție pe imagini sursă Cityscapes & COCO față de `DEV-synth` |
| **`DEV-synth v1`** (`484` cadre, `DEC-007`) | Dezvoltare rapidă & selecție preliminară `E01–E32` | `EXPLORE` | Iterații nelimitate; zero fitare de parametri |
| **`RA-60`** (`road_anomaly_60.json`) | Reproducere & paritate baseline (`UEM`, `FlowCLAS`, `RbA`) | `EXPLORE` / `CONFIRM` | **Notă contaminare:** `UEM` (`step=1500`) și `FlowCLAS` (`epoch=284`) au selecție upstream pe RA; raportat descriptiv/paritate |
| **`DEV-real`** (`LaF-229` + verificare robustețe `LaF-1030`) | Evaluare confirmatorie reală (`E01–E32` lista scurtă) | `CONFIRM` | **Zero fitare pe LaF!** Max **9 configurații noi** pe `LaF-229` (11/20 consumate de `H-v1`) |
| **`SELECT`** (`SMIYC-OT-val-30`, `SMIYC-AT-val-10`) | Selecție finaliști & cross-domain (zero fitare) | `CONFIRM` | Raportat cu IC95 bootstrap; max 2 decizii de selecție |
| **`HOLDOUT`** (`LaF-NoKnown` + `FS-LaF val`, `HOLDOUT_SEALED.tar.age`) | Evaluare finală oarbă (decriptată de Artur) | `FINAL` | O singură rulare după freeze; `FS-LaF` marcat cu selecție upstream `FlowCLAS`; `LaF-NoKnown` raportat și fără suprapuneri `FS-LaF` |
| **`SOS`** (`Street Obstacle Sequences`, 20 secv / 1.129 cadre, `CC-BY-4.0`) | Test extern 100% curat | `FINAL` | O singură rulare după freeze; zero expunere upstream pe orice checkpoint |

---

## 2. Arhitectura & Ipotezele Centrale

1. **Normalizare transductivă per-imagine pe drum (zero-GT):**
   $$q_m(v) = \frac{1 + \#\{u \in R : s_m(u) \ge s_m(v)\}}{1 + |R|}$$
   unde $R$ este masca de drum prezisă (cu găurile umplute; rezervă pe jumătatea inferioară dacă $|R| < 1000$ px).
2. **Baseline 0-parametri (`E05`, reper minim obligatoriu):** fuziunea Fisher $S_{\text{Fisher}}(v) = -\sum_m \log q_m(v)$.
3. **Ipoteza H1 (Nivel 1 — Pixel Gating GPU `<50k` params):** dezacordul cross-paradigmă $|q_U - q_F|$ + canalele interne UEM (`ood`, `idd_max_logit`, `idd_under_ood`, `sem_argmax`) + context local (`7×7`, `31×31`) depășesc `Fisher` (0 parametri).
4. **Gate `Coverage@K` (31 Decembrie — Săptămâna 1):**
   - Măsurăm câte dintre cele `92` obstacole mici cu suprapunere zero (din `D0`) sunt recuperate de `FlowCLAS` și de propunerile multi-sursă `SAM 2.1` (`Coverage@K` pe `50–256 px`).
   - Dacă `Coverage@32` pe `50–256 px` este `< 50%` pe `DEV-real`/`DEV-synth`, **Tiny RGB Obstacle Detector** (`0.2–0.8M` params la stride `2/4`) urcă imediat în **`P0` (Săptămâna 2)**; altfel rămâne `P1`.
5. **Ipoteza H2 (Nivel 3 — Contribuția centrală a articolului):** **SAM 2.1 Mask-Utility Meta-Scorer** (`MLP 48→64→32→3` antrenat GPU pe `TRAIN` cu `p+, p0, p-`, geometrie `H-τ1c` și consens experți) cu corecție reziduală continuă:
   $$S(x) = D(x) + \lambda \frac{\sum_{j: x \in M_j} q_j (p_j^+ - p_j^-)}{1 + \sum_{j: x \in M_j} q_j}$$
   unde $\lambda$ se fixează exclusiv pe `TRAIN-VAL` / `DEV-synth` (niciodată pe `LaF`).

---

## 3. Alocarea celor 9 Configurații Confirmatorii pe `LaF-229` (`CONFIRM`)

1. `FlowCLAS raw` (`E02`)
2. `FlowCLAS official + SAM 2.1` (`E03`)
3. `UEM + FlowCLAS` — fuziune **Fisher 0-parametri** (`E05`, baseline multi-expert)
4. `UEM + FlowCLAS` — **Pixel Gating CNN `<50k`** antrenat GPU (`E12`)
5. `UEM + SAM 2.1 + Meta-Scorer` (`E13/E22` control single-expert)
6. `Fuziune + SAM 2.1 + Meta-Scorer` (`E24`, ipoteza H2)
7. `Fuziune + SAM 2.1 + Tiny RGB Detector` (`E28`, sau `UEM z=2 + FlowCLAS + Meta-Scorer` dacă Tiny RGB nu trece gate-ul)
8. `RbA Swin-L` individual (sau control single-expert antrenat la aceeași capacitate, dacă RbA nu trece time-box-ul de 2 zile)
9. Candidatul finalist (`E30` ansamblu complet sau `E31` Efficient/distilat, ales pe `DEV-synth` + `TRAIN-VAL` înainte de rulare)

---

## 4. Criterii de Promovare, Kill-Gate & Evaluare

- **Kill-gate module antrenabile (`H1`, `H2`, `Tiny RGB`):** un modul antrenat pe GPU intră în ansamblul finalist **numai dacă** bate baseline-ul `Fisher` (0 parametri) pe `f1_mean` cu $\Delta \ge +1.5\text{ pp}$ sau pe `recall_50_256` cu $\Delta \ge +3.0\text{ pp}$ (cu IC95 bootstrap pereche pe secvențe `> 0`), fără să scadă `AP` cu mai mult de `1.0 pp` și fără să crească `fp_per_frame` cu mai mult de `+0.1`.
- **Criteriu de promovare față de cel mai bun expert individual (`UEM` / `FlowCLAS`):** $\Delta\text{f1\_mean} \ge +3.0\text{ pp}$, $\Delta\text{recall}_{50\text{–}256} \ge +5.0\text{ pp}$, $\Delta\text{AP} \ge -1.0\text{ pp}$, $\Delta\text{fp/frame} \le +0.1$, cu bootstrap pereche pe secvențe (`2.000` replici, `seed=0`, corecție Holm pentru comparații multiple).
- **Două regimuri de evaluare raportate mereu împreună:** (a) protocol oficial SMIYC (`thresh_p` best pixel-F1) și (b) protocol operațional (`thresh_p` înghețat din `TRAIN-CAL`).
- **Două categorii de latență (măsurate `ABAB` end-to-end fără cache, `30` warm-up + `200` cadre):** **Full** (performanță maximă) și **Efficient** (`p50 ≤ 1.05× UEM`).
- **Grupuri CoreWeave Forge:** `V2-01-baselines` · `V2-02-complementarity` · `V2-03-pixel-fusion` · `V2-04-sam-proposals` · `V2-05-mask-scorer` · `V2-06-tiny-detector` · `V2-07-full-ensemble` · `V2-08-efficiency` · `V2-09-selection` · `V2-10-final`.
- **Reguli nenegociabile păstrate:** `eval/` și `manifests/` înghețate (`verify_hashes.py verify`), un singur proces GPU prin `gpu_queue_runner.py`, zero imagini sărite, zero scoruri nefinite, `02_DOCUMENTATIE_ARTUR/` neatins, raportare onestă a tuturor eșecurilor și OOM-urilor.

---

## Amendament `AMD-V2-S2-TINY-01` (2026-12-25 · ratificat din `coord/DECISIONS.md`, comis în `636ef80` înaintea oricărui scor Tiny RGB, cod de antrenare sau job GPU)

- **Origine:** auditul #74, corecțiile 2 (P1), 3 (P2) și 6 (P3). Amendează `PREREG_V2 §4` pentru modulele antrenate pe `roadobs.train_paste.TrainPasteSampler`: Tiny RGB (`V2-21`) și, prin extensie, `E28` și orice modul `H1`/`H2` care învață din aceleași lipiri.
- **Motiv:** eșantionatorul refolosește geometria `DEV-synth v1` (`scale_object`, inelul de 4 px, aceleași 4 binuri de arie), iar `TRAIN-CAL v1` are aceleași 4 binuri și lipiri cu margine estompată. `UEM`, `FlowCLAS` și `E05` nu au fost antrenate pe acest generator. Pe `DEV-synth`, `TRAIN-VAL` și `TRAIN-CAL`, Tiny RGB e deci avantajat față de referință.
- **(a) Etichetarea „in-generator”:**
  - Orice metrică a unui modul antrenat pe `TrainPasteSampler` pe `DEV-synth-v1`, `TRAIN-VAL` (`train_val`) sau `TRAIN-CAL-v1` se raportează cu tag-ul Forge `in-generator` și câmpul JSON `generator_overlap: true`.
  - Aceste rezultate servesc doar pentru dezvoltare (`EXPLORE`): alegerea checkpoint-ului, hiperparametri, fixarea lui `λ` (§2.5).
  - **Nu ajung singure** nici pentru kill-gate-ul §4, nici pentru criteriul de promovare față de cel mai bun expert.
- **(b) Kill-gate-ul §4 pe obstacole reale (pragurile §4 rămân neschimbate):**
  1. **`RA-60`, o singură evaluare pe versiune.**
     - Versiune = (`ckpt_sha256`, hash-ul config-ului de evaluare), fixate într-un commit înaintea rulării.
     - Cel mult **3 versiuni** Tiny RGB / `E28` pe `RA-60` în toată campania, toate raportate, inclusiv cele negative.
     - Comparația e pereche cu `E05` pe `RA-60` (`results/v2/e05_fisher_ra60.json`), cu bootstrap pe secvențe (`2.000` replici, `seed=0`).
     - Evaluarea e conservatoare: selecția upstream a `UEM` și `FlowCLAS` pe RA favorizează baseline-urile (`PREREG_V2 §1`).
     - Rezultatul e descriptiv (`EXPLORE`), dar e o **condiție necesară**: doar o versiune care trece §4 față de `E05` pe `RA-60` poate consuma slotul LaF.
  2. **Slotul `E28` pe `LaF-229` (`PREREG_V2 §3`, slotul 7, din bugetul de 9; azi 3/9 consumate).**
     - Config-ul se înregistrează în `configs/method/` (hash) înaintea rulării. Rularea e unică.
     - **Acesta e testul decisiv** al kill-gate-ului.
     - Dacă nicio versiune nu trece pasul 1, slotul 7 trece la alternativa din §3 (`UEM z=2 + FlowCLAS + Meta-Scorer`).
- **(c) Control nul anti-scurtătură (in-generator, obligatoriu înaintea pasului (b)1 pentru fiecare versiune):**
  - **Construcție:** 296 de cadre `train_val`, `epoch` constant, hash-ul setului logat. Se generează două seturi cu aceeași geometrie și același blending ca la antrenare (alfa premultiplicat, potrivirea culorii, defocalizare, zgomot):
    - **N1, decisiv:** petice de drum din același cadru, decupate cu forma unei măști COCO `train_val` și lipite în altă poziție de drum. Vizual sunt aproape invizibile; singurele indicii sunt artefactele lipirii.
    - **N2, descriptiv:** petice Cityscapes non-drum (din alt cadru `train_val`) cu aceeași formă.
    - **Cadre curate:** aceleași cadre, fără nicio lipire.
  - **Prag de operare `t_op`:** cel mai bun F1 pe pixel pe lipirile COCO reale din același set `train_val`.
  - **Regula de lovire:** un petic e „lovit” dacă ≥ 50 % din pixelii lui au scor ≥ `t_op`. Aceeași regulă se aplică lipirilor COCO reale (rata de referință).
  - **Criteriul de eșec (`shortcut`):** rata de lovire N1 > **10 %** (absolut) sau > **0.25 ×** rata pe lipirile COCO reale. O versiune marcată `shortcut` nu se evaluează pe `RA-60` sau pe LaF și se raportează ca negativă (tag `negative`).
  - **Raportate mereu:** FP/cadru pe cadrele curate (componente ≥ `thresh_instsize` peste `t_op`), aceeași valoare pe cadrele cu lipiri (în afara lipirilor și a halo-ului), și rata N2.
- **(d) Generatorul fixat înaintea antrenării (corecțiile 1 și 6, cod `36edbcd`):**
  - `train_paste` folosește alfa premultiplicat: defocalizarea e o convoluție normalizată peste pixelii obiectului, iar halo-ul ia culoarea celui mai apropiat pixel al obiectului. Pe 15 cadre `train_fit`, **0/12.874** pixeli de halo ies din intervalul [drum, marginea obiectului] ± 6 DN; codul vechi dădea **3.481/8.215 (42,4 %)**.
  - Căile deschise sunt restrânse la orașele și ID-urile COCO ale rolului eșantionat.
  - Arborele `data/COCO/annotations/ood_seg_train2017` e fixat prin `OOD_SEG_TREE_SHA256 = 053003e69728e0c0c4619a050383698d54984c8881d8c30573cf3eee37437697` (19.485 fișiere = numărul DEC-010; regula: SHA-256 peste liniile sortate `<sha256(fișier)>  <nume>`), verificat o dată la startul fiecărei antrenări și propus pentru `DEC-011`.
  - Formularea „blending realist” e retrasă: e *un* generator de lipiri moi, nu o pretenție de realism fotometric.
- **(e) Slotul TRAIN-CAL Tiny RGB (corecția 3, plan):**
  - Regimul (b) pentru Tiny RGB cere un slot nou `tiny_rgb_v<k>` în `manifests/train_cal_v1_slot_pins.json`.
  - Ordinea: (1) job-ul cache (`TRAIN-CAL`, prin coadă); (2) `python -m roadobs.train_cal_cache --emit-pins`; (3) **`DEC-011` scris de Gemini** (proprietarul `manifests/`), cu cele 3 SHA-256 complete, apoi `verify_hashes generate --force --decision DEC-011`; (4) abia apoi `calibrate` și `verify-calibration`. Fără `--allow-unfrozen`. Până la `DEC-011`, Tiny RGB nu are niciun număr în regimul (b).

---

## Amendament `AMD-V2-S2-H1-01` + `ADD1` + `ADD2` + `ADD3` (2026-12-25/26 · `DEC-011` · ratificat de Gemini Neon `xhigh` în `protocol/PREREG_V2.md`; așteaptă ratificarea cross-model GPT-6.3-Astra `ultra` înaintea execuției GPU H1)

- **Origine & Precedență:** consolidarea normativă a `AMD-V2-S2-H1-01` (`715ffa8`), `ADD1` (`84a5136`), `ADD2` (`ec71446`) și `ADD3` (`8a6adfb`) din `coord/DECISIONS.md` (răspuns la auditurile #77–#80). Unde se contrazic, addenda-urile mai noi au prioritate (`ADD3` > `ADD2` > `ADD1` > `H1-01`). **Pragurile kill-gate și de promovare din `PREREG_V2 §4` rămân complet neschimbate.**
- **1. Amendamente explicite la `PREREG_V2 §2.5` și `§3.9`:**
  - `§2.5`: pentru `H1` și `H2`, `λ` și hiperparametrii se fixează **exclusiv pe `TRAIN-VAL`** (`h1_train_val_v2.manifest.json`, 296 cadre, `UEM fp32` + `FlowCLAS raw`). `DEV-synth` iese din deciziile H1/H2 (are doar `UEM tf32_wb9`; amestecul de precizii e interzis).
  - `§3.9` & plafon `RA-60`: plafonul global de **3 versiuni `RA-60`** rămâne neschimbat (`V2-21` Tiny RGB a consumat v1 `0c1qg6be` și v2 `im74ij8r`, ambele `FAIL`, și este **`stopped`**). Rămâne o singură versiune liberă (**v3/3**), disputată de cel mult **6 candidați** `H1`/`H2` listați cu config SHA într-un commit **`SELECT-FREEZE-H`** înaintea evaluării pe `TRAIN-VAL` (`H2` intră doar dacă primește un AMD separat de buget cache înainte de `SELECT-FREEZE-H`). Prin urmare, cel mult unul dintre `E12` (`H1`) și `E24` (`H2`) ajunge la `RA-60 v3` și în slotul său `LaF-229`; slotul celuilalt rămâne `not-run: RA-60 budget`.
- **2. Rolurile datelor (`DEC-010` + `DEC-011`) și divulgarea suprapunerii cu antrenarea experților:**
  - **`FIT`:** `TRAIN-FIT-H1-v2` (`manifests/h1_train_fit_v2.manifest.json`, `300` cadre stratificate pe cele 14 orașe `train_fit`, `170` secvențe, `set_sha256 760e3792…`) — singurul split pe care se ajustează greutăți (`cs_obj_prob = 0`, `n1_neg_prob = 0`; orice rulare viitoare cu `cs_obj_prob > 0` folosește exclusiv `PasteConfig.cs_obj_set = "void_v2"` — doar clasele void `4 static` și `5 dynamic`, fără fallback).
  - **`SELECT-dev`:** `TRAIN-VAL-H1-v2` (`manifests/h1_train_val_v2.manifest.json`, `296` cadre / `296` secvențe, `set_sha256 23293704…` = `ValSet` pilot1/pilot2) — early stopping, checkpoint, hiperparametri, `λ`, selecția câștigătorului.
  - **`N1-gate` + „curat”:** `N1-VAL-H1-v2` (`manifests/h1_n1_val_v2.manifest.json`, `296` cadre / `296` secvențe, `set_sha256 3fcae579…`, `n1_base_set_sha256 f40acbb8…`, `clean_halo_px = 4`) — petice de drum N1 pe baza `train_val` fără lipiri; „curat” = pixelii `label == 0` în afara dilatării Chebyshev cu `4 px` a `target ≠ 0` (`clean_road_mask`), iar FP-urile curate = componentele 8-conexe `≥ 10 px` după restrângerea la masca curată.
  - **`CAL`:** `TRAIN-CAL-v1` (`DEC-010`, `295` cadre) — exclusiv calibrare regimul (b); zero antrenare, zero selecție.
  - **`DEV-synth-484`:** doar descriptiv (`precision_mismatch: tf32-inputs` dacă se raportează ulterior); zero decizii H1/H2.
  - **Scurgere experți → meta-model (declarată):** `TRAIN-FIT-H1`, `TRAIN-VAL`, `N1-VAL` și `TRAIN-CAL` provin din `Cityscapes train + COCO train2017` (date văzute la antrenarea upstream a `UEM D-D` și `FlowCLAS`). Toate metricile pe aceste split-uri poartă tag-urile `in-generator` **și** `expert-train-overlap`. Testul real de transfer rămâne kill-gate-ul `RA-60 v3` (și apoi slotul `LaF-229`).
- **3. O singură precizie UEM (`fp32`), paritate FlowCLAS & buget cache GPU H1:**
  - Toate split-urile H1 (`TRAIN-FIT-H1`, `TRAIN-VAL`, `N1-VAL`, `TRAIN-CAL`, `RA-60`, `LaF-229`) folosesc **exclusiv `uem_dd_z1_fp32`** (`stride 140×140`, `518×1036`, `z=1`) și **`FlowCLAS score_raw`** (`[0, 1]`, FP16).
  - Paritatea FlowCLAS măsurată pe `DEV-synth-v1` (`scripts/v2_flowclas_cache_parity.py`, Forge `3k5rk7uy`, `75a9e084…`): **484/484 cadre identice bit cu bit** între `flowclas_raw` (`675dd40e`) și `flowclas_official_sam` (`9bdaa80e`). Pe `RA-60`/`LaF-229` (`4f11bdc0`), echivalența `q_F` este declarată explicit ca **argument de cod** (diferă doar hook-ul `timing` și netezirea SAM), nu ca măsurătoare directă.
  - Cele **6 joburi de cache H1** (`UEM fp32` + `FlowCLAS raw` × `{TRAIN-FIT-H1, TRAIN-VAL, N1-VAL}`: `892` cadre, `~12,1 h` GPU, `~13,13 GiB` → `~38,36 / 40,0 GiB` total cache) rulează **exclusiv** prin `scripts/v2_h1_cache_job.py` (refuză dacă `flowclas.py ≠ 675dd40e…` sau `uem_dd.py ≠ fb61f755…`, arbore murdar, manifest neînghețat sau în afara cozii GPU), precedate de 2 dry-run-uri pe 1 cadru (`--dry-run`, Forge `disabled`, `*_dryrun1`, `du -sb`) după auditul GPT-6.3-Astra.
- **4. Regula completă de selecție, gate-ul N1 validat pe scurtătură plantată & protocolul claim-ului de buget (`ra60_budget`):**
  - **Ordine obligatorie:** (1) control pozitiv `h1_input_ring2px_v1` (inel 2 px în canalul `|q_U − q_F|` pe 50% din lipirile FIT, injectat pe N1-VAL; model plantat = primul candidat din `SELECT-FREEZE-H`, antrenat din arbore curat și Forge `online`, cu model plantat competent: `COCO ≥ 0,50`, FP curate `≤ 0,50/cadru` și `≤ 50%` cadre; declanșează `is_shortcut: true`) — dacă eșuează, gate-ul e neinformativ și **v3 nu se consumă**; (2) gate **N1 absolut** pe `N1-VAL` pentru **fiecare** dintre cei `≤ 6` candidați (`n1_hit_rate ≤ 0,10` și `≤ 0,25 × coco_hit_rate`; rata N1 a `E05` raportată descriptiv lângă H1, nu relaxează gate-ul; JSON-urile scriu `set_digests = {coco, n1, clean=n1_base, n1_base}` și `planted_cue = {injected: false, n_injected: 0}` pe gate); (3) filtrul `§4` pe `TRAIN-VAL-296` față de `E05` (`Δf1_mean ≥ +1,5 pp` sau `Δrecall_50_256 ≥ +3,0 pp`, **ambele cu limita inferioară IC95 bootstrap pereche > 0**, `N_BOOT = 2000`, `seed = 0`, plus gărzile `ΔAP ≥ −1,0 pp` și `Δfp_per_frame ≤ +0,10`); (4) câștigător = cel mai mare `Δf1_mean` dintre candidații care trec **atât N1, cât și §4** (departajare `|Δ| < 0,1 pp`: mai puțini parametri, apoi ordinea `SELECT-FREEZE-H`). Dacă niciun candidat nu trece, **v3 nu se consumă, fără fallback**.
  - **Limita controlului pozitiv (declarată):** inelul e injectat după experți (validează doar lanțul H1, nu absența reacției experților la lipiri); N1 PASS e condiție necesară, nu suficientă.
  - **Punct unic de evaluare cu buget (`roadobs.ra60_budget`):** Faza 1 `open_budgeted_scoring` (HEAD curat, job curent în coadă, `laf_manifest` obligatoriu, fără claim) → Faza 2 `claim_budgeted_slot(info, frun)` în interiorul `ForgeRun` live `online`, imediat înaintea primei etichete (`O_EXCL` per slot `budget_claims/RA-classic-60/slot_v{idx}.json`, pin-uri + claim-uri `≤ 3`, etichete citite exclusiv prin `BudgetClaim.label_loader`, maxim un `void` + o reîncercare dacă run-ul anulat e `negative` în Forge, gate LaF verificat direct în Forge cu `kill_gate_vs_e05_pass == 1` și `claim_sha256`, gardă AST `private_call_sites`).
