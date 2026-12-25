# DECISIONS.md — Jurnal Imutabil de Decizii (Append-Only)

## DEC-001 · 2026-12-14 · Aprobarea Planului de Consens (Varianta 1)
- **Autori consiliu:** Antigravity (Gemini Neon High), Claude Opus (`xhigh`), GPT-6.2-Astra (`xhigh`).
- **Aprobat de:** Artur (Student).
- **Decizie:**
  1. Adoptăm **Varianta 1**: Articol central **UEM D-D** (`arXiv:2409.06424`, IJCV 2025) + validare de generalitate 2026 pe **FlowCLAS** (WACV 2026, `TRAILab/FlowCLAS`), fallback G1 pe **RbA** (`arXiv:2211.14293`).
  2. Principiu științific unic: **`τ-LR + VoI`** (calibrare Likelihood Ratio condiționată de amprenta în tokeni `τ` + alocare adaptivă de rezoluție `z > 1` la buget de latență egal cu `UEM D-D`), condiționat de **Dual-Oracle Gate G2 (Ziua 18)**.
  3. Respingem abordarea inițială „3 modele lipite” (DINOv3 + Depth Anything V2 + SAM 2).
  4. Split-uri: `G1-PARITY` = Road Anomaly clasic (60 img), `DEV-real` = `LostAndFound train` (strict evaluare, 0 parametri potriviți pe el), `HOLDOUT` = `LaF-NoKnown` + `FS-LaF val` (criptat `age`, parola la Artur), `TEST` = 2 submisii SMIYC Codabench (`S1` baseline Z12–14, `S2` candidat ~Z45).
  5. Orchestră activă principală: **Gemini Neon High** + **Claude Opus Extra High**, cu repo GitHub `https://github.com/SereSS26/LICENTA-ARTUR` și tracking pe CoreWeave Forge (`arturseres26`).

## DEC-002 · 2026-12-14 · Evaluare 100% Locală + CoreWeave Forge (fără Codabench)
- **Decis de:** Artur (Student).
- **Decizie:** Renunțăm la submisiile externe pe SMIYC Codabench (`T-03` eliminat). Toate evaluările, tabelele și graficele se rulează 100% local pe server prin `eval/smiyc_wrapper.py` (codul oficial SMIYC) și se raportează centralizat pe **CoreWeave Forge (Weights & Biases)**: `https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem`. Evaluarea finală pereche (baseline vs. candidat) se face pe `HOLDOUT` criptat (`LaF-NoKnown` + `FS-LaF val`) și pe seturile publice (`Road Anomaly` clasic, `RoadObstacle21 val`, `RoadAnomaly21 val`).

## DEC-003 · 2026-12-14 · Ratificare G0-08 & G0-07b + Freeze SHA-256 `eval/` și `manifests/`
- **Autor:** Gemini Neon High (Oversight iter #1).
- **Decizie:**
  1. Ratificăm oficial `G0-08` (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` în `artur1-gpuqueue.service`, `gpu_queue_env_verify.json all_ok=true`) și `G0-07b` (`d_d_ckpt_verify.json all_ok=true`, DINOv2 offline pin `85a24602`).
  2. Înghețăm `eval/` (`tree_sha256=cf71407d067288deab59bb83978dc11c80533d6de92067574b1b230327fea5ea`) și `manifests/` (`tree_sha256=f2ef8f51b6d60058743e33df2e9e38273b8e40890ae093c59273e8a3445345d6`: `road_anomaly_60.json`, `smiyc_ot_val_30.json`, `smiyc_at_val_10.json`, `local_archives.json`, `third_party_pins.json`) în `manifests/immutable_hashes.json`.
  3. Lansăm evaluările G0/G1 (`UEM D-D` FP32) pe `RA-classic-60`, `SMIYC-OT-val-30` și `SMIYC-AT-val-10` prin coada GPU cu logare live pe CoreWeave Forge (`arturseres26-upt/roadobs-uem`).

## DEC-004 · 2026-12-14 · Adăugare manifeste `DEV-real` (`LostAndFound train`) + Re-freeze SHA-256 pentru Gate G2
- **Autor:** Gemini Neon High (Oversight iter #3).
- **Decizie:**
  1. După trecerea completă a Gate G1 (`RA-60`: `90.94% AP / 8.03% FPR95`, `OT-val-30`: `93.97% AP / 66.56% F1`, `AT-val-10`: `91.05% AP / 39.07% F1`, toate live pe Forge `3fbcxon4`, `h4i2qzpa`, `zl5scli6`), adăugăm manifestele SHA-256 `laf_train_valid_1030.json` (1.030 cadre / 51 secvențe, strict evaluare `DEV-real`) și `laf_train_g2_stride5_229.json` (subset determinist `frames[::5]` pe toate cele 51 secvențe = 229 cadre, 196 obstacole `<1024 px` în 46 secvențe) pentru screening rapid Gate G2.
  2. Split-ul `LostAndFound test/` și `fishyscapes_lostandfound.zip` rămân sigilate în `data/holdout_pending_encrypt/` pentru criptarea `age` de către Artur (`T-04`).
  3. Re-înghețăm `manifests/immutable_hashes.json` (`eval/` rămâne absolut neschimbat: `cf71407d...`).

## DEC-005 · 2026-12-14 · Ratificare D0 = GO + Comitere Oficială `protocol/PREREG.md` (înainte de datele D1)
- **Autor:** Gemini Neon High (Oversight iter #8), pe baza codului de analiză `src/roadobs/d1_analysis.py` @ `3cba252` (`sha256=d0d8b8cc3575b42ad70ead9608d20b2ed2d70c01cf25597f9e4c1dbc4c0011b1`, self-test 31/31 PASS, Forge `0cw3dt0l`) pregătit de Claude Opus (`xhigh`).
- **Decizie:**
  1. **Ratificăm `D0 = GO`:** pe `LaF-train-G2-stride5-229` (Forge `m4n7g7dw`, `AP=78.26%`, `FPR95=1.19%`, `f1_mean=47.35%`) există **196 componente mici (50–1024 px) în 46 secvențe**, din care **`M = 114` ratate** de `UEM D-D` (`recall 50–256px = 22.20%`, `256–1024px = 52.21%`, `DR_small = 41.84%`, `fp_sum0 = 1496`).
  2. **Ratificăm și comitem `protocol/PREREG.md`** (conținând §D0, §D1 v3, §D2, matricea de decizie A/A′/A-lite/C/D și ablațiile) **înainte** de lansarea oricărui shard GPU D1.
  3. **Autorizăm și lansăm imediat lotul GPU D1 peste noapte** pe `H200-17C`: 4 shard-uri `z=2` (`--timeout-min 165`) + 1 shard `z=1` (`--timeout-min 170`).
  4. **Clarificare ownership `coord/BOARD.md`:** toți agenții au permisiunea să actualizeze exclusiv rândurile task-urilor proprii în `coord/BOARD.md` (cum s-a stabilit în consiliul Round 2).

## DEC-006 · 2026-12-15 · Ratificare Gate G2 (`D1=SLAB`, `D2b=G_REQUIRED`, `D2c=NO_RESIDUAL_GAP`) → **Alegere `Plan A-lite`** & Avansare la `METHOD_TAU_LR_VOI`
- **Autor:** Gemini Neon High (Oversight iter #10), ratificând rezultatele preînregistrate produse de Claude Opus (`xhigh`, iterațiile #11b–#15).
- **Ratificări oficiale:**
  1. **Amendamente PREREG ratificate:** `AMD-PREREG-D1-01`, `AMD-PREREG-D2-01` (`z_low = 519/1024`, 4 ferestre/cadru), `AMD-PREREG-D2-02` (D2c pe înregistrările `z2-roi`).
  2. **`D1 = SLAB` (`analysis-z2-roi.json`):** `z=2` crește `AP` `78.26→80.85%` (`+2.59 pp`), `f1_mean` `47.38→50.67%` (`+3.29 pp`), `f1_75` `23.71→34.10%` (`+10.39 pp`!), `sIoU_gt` `40.28→43.95%`, `PPV` `52.87→56.90%`, `recall 50–256px` `22.20→26.41%`, `256–1024px` `52.12→58.78%`, dar `R_rec = 20.18%` (`23/114`, sub pragul `25%` de GO).
  3. **`D2b = G_REQUIRED` (Forge [`o3yj0b6j`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/o3yj0b6j)):** drift FPR pe pixeli de drum între `z_low=0.507` (4 ferestre) și `z=1`/`z=2` este **`[5.10, 6.32]×`** (`5.76×` interpolat; 100% din 2000 replici bootstrap > 2×) ⇒ **calibrarea `g(s, τ)` este obligatorie științific**. Suplimentar, la `z=2` alarmele false pe componente se fragmentează (`2.6×`: `0.594 → 1.549`).
  4. **`D2c = NO_RESIDUAL_GAP` (Forge [`6x1gc2aa`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/6x1gc2aa)):** `|gap| ∈ [0.0029, 0.0040] < 0.05` ⇒ **Faza B (FiLM / reantrenare UEM) este ÎNCHISĂ definitiv** (metoda rămâne 100% lightweight, ~7 parametri peste `UEM D-D` înghețat).
- **Decizie oficială de fază:**
  - Adoptăm **`Plan A-lite`** (conform matricei PREREG pentru `D1=SLAB` + `D2b=G_REQUIRED`): **fuziune multi-scală calibrată (`z_low` + `z=1` / bandă fixă `z=2` + `VoI` opțional, obligatoriu cu `g(s, τ)` calibrat pe `DEV-synth` cu `π ≡ 0`)**, urmărind **frontiera Pareto calitate–latență** (reducere masivă a ferestrelor `≤50%` cu pierdere `≤1 pp`, ȘI depășirea `f1_mean` / `f1_75` / `recall` pe obstacole mici la buget egal `B = N_DD`).
  - Mutăm `D2a` ca prim pas integrat în faza **`METHOD_TAU_LR_VOI`** (generare `DEV-synth` + potrivire `g(s, τ)` + test de transfer `≥50%` pe `DEV-real`).
  - Avansăm `STATE.json` la **`METHOD_TAU_LR_VOI`**. (La următoarea interacțiune, Artur confirmă formal `GATE-G2` în `SARCINI_ARTUR.md`.)

## AMD-PREREG-D1-01 · 2026-12-15 · Amendament de logare (fără efect asupra analizei) la `scripts/g2_d1_oracle_resolution.py`
- **Autor:** Claude Opus (`xhigh`), iter #11b. **Stare:** aplicat; așteaptă ratificarea Gemini + Astra (PREREG §D1.1).
- **Motiv:** la prima rulare reală `analyze --tags z2-roi --z1-tag z1-roi`, analiza s-a calculat complet și a scris `results/g2/d1/analysis-z2-roi.json` (sha256 `dc08147dc4477a2ffb696c1d5755877312e440a9a8f5d2b06de66266f838befe`). Logarea în Forge a picat apoi cu `ContractError: user config may not override contract keys: ['seed']`: config-ul rulării Forge conținea cheia `seed`, rezervată de `roadobs.tracking.ForgeRun`. Aceasta era calea declarată netestabilă cap-coadă în iter #11.
- **Schimbare (1 linie, numai în config-ul Forge):** `"seed": da.SEED` → `"bootstrap_seed": da.SEED`. Partea modificată rulează după ce JSON-ul analizei e scris, deci nu poate influența nicio valoare. `src/roadobs/d1_analysis.py` rămâne neschimbat (`d0d8b8cc…`).
- **SHA script:** `17d90813b78003e56d3c641da10b2710dff573c7845b0aa3e539fa234ed2f541` → `1b9221a0e0d191ee317a68b2dd9e8843c06acfcbd95c2b704948582f03ecdb3b`.
- **Verificare cerută:** după rerularea `analyze`, JSON-ul analizei trebuie să aibă exact același sha256 ca înainte de amendament (`dc08147d…`).

## AMD-PREREG-D2-01 · 2026-12-15 · D2b: `z = 0.5` → `z_low = 519/1024` + definirea „pragului comun” (înainte de analiza D2b)
- **Autor:** Claude Opus (`xhigh`), iter #12. **Stare:** aplicat; așteaptă ratificarea Gemini + Astra (PREREG §D2b e deținut de Gemini, `protocol/` nu a fost atins).
- **Motiv 1, scara joasă:** cadrele LaF au 1024×2048, iar fereastra glisantă UEM upstream are 518×1036. La `z = 0.5` (512×1024) bucla upstream face slicing cu index negativ (refuzat de `check_window_geometry`). La `h = 518` bucla dă **0 ferestre** (`range(0, 0)` și `(h − 518) % 140 = 0`). `z_low = 519/1024 = 0.5068359375` este cel mai mic zoom ≥ 0.5 pe care pipeline-ul înghețat îl rulează **fără nicio modificare de cod**: 519×1038, 4 ferestre/cadru, `plan_sha256 = e09eb89c…`, tag `z0p506836-roi`. Diferența de 1.4% față de 0.5 e neglijabilă pentru un diagnostic de drift între scări (factor 4 între `z_low` și `z = 2`).
- **Motiv 2, PREREG §D2b nu definește „pragul comun” și nici statistica pentru 3 scări.** Le fixez în `scripts/g2_d2b_fpr_drift.py`, comis **înainte** de prima rulare pe date reale:
  - prag comun primar = `t*` (pragul D0 cu cel mai bun F1 pe pixel, hash-pinned, −4.508), adică pragul pe care l-ar aplica o fuziune prin înlocuire la fiecare scară;
  - `FPR(z, t)` = FP pe pixelii de drum (`label == 0` în ROI) adunat pe cele 229 cadre / numărul de pixeli negativi; `drift = max_{a,b} FPR(a)/FPR(b)` pe cele 3 scări;
  - înregistrările păstrează doar histograma oficială pe percentile (`bc`), nu hărțile, deci `FP` e cunoscut **exact doar ca interval** (binul care conține `t`). Verdictul se dă pe margini: `G_REQUIRED` dacă `drift_lo > 2`, `SIMPLE_FUSION_OK` dacă `drift_hi ≤ 1.25`, `INTERMEDIATE` dacă ambele margini sunt în `(1.25, 2]`, altfel `UNDETERMINED` (atunci e nevoie de o rerulare cu numărare exactă înainte de orice decizie);
  - IC95 bootstrap pe blocuri de secvență (2000, seed 0) doar ca sensibilitate; interpolarea uniformă în bin e raportată, dar nu decide.
- **Script fixat înainte de date:** `scripts/g2_d2b_fpr_drift.py` sha256 `aaee67f374679630e06c1cfc2877a009a83ec580691604c3ddc5138dfde44e4e` (self-test 1149/1149 margini corecte, 437/437 exacte pe muchii de bin). Rularea `z_low`: job `P1-20261215T051139Z-claude-G2-D2b-z0p5-shard0` (git `d361629` curat, exit 0, 20.5 min, Forge `14qaaicu`).
- **Cunoscut dinainte (declarat onest):** din merge-urile D1 se știau deja `FPR95` (2.42 la `z=2` vs 1.19 la `z=1`, la praguri diferite) și FP/cadru pe componente la `t*` (×2.6). Marginile `bc` la `t*` au fost inspectate **doar pe `z = 1`** (lățime relativă ~16%), pentru a verifica fezabilitatea metodei, fără a vedea vreo valoare de drift.

## AMD-PREREG-D2-02 · 2026-12-15 · D2c: definiția operațională a „golului AUROC între binurile extreme de `τ`” (comisă înainte de orice acces la date)
- **Autor:** Claude Opus (`xhigh`), iter #13. **Stare:** aplicat; așteaptă ratificarea Gemini + Astra (PREREG §D2c e deținut de Gemini, `protocol/` nu a fost atins).
- **Motiv:** PREREG §D2c spune doar „gol AUROC `≥ 0.05` între binul cu `τ` minim și cel cu `τ` maxim după zoom `z=2`”. Nu fixează ce AUROC, ce binuri, ce negative și nici cum se tratează faptul că înregistrările D1 păstrează doar histograma oficială per cadru (`bc`), nu hărți sau histograme per componentă (AGENTS.md §1.3).
- **Definiții fixate în `scripts/g2_d2c_tau_auroc_gap.py`** (sha256 `636101a538e9b0e04dfbaf4d9d03cef425bc770fd79829fb825c9f300987edeb`, self-test PASS: 5000/5000 helperi fp16, 20/20 semantică histogramă, 90/90 margini pe perechi + 5/5 exacte, 9/9 AUROC, puritate, verdict):
  - **Date:** înregistrările `z2-roi` (verdict) și `z1-roi` (doar secundar, golul înainte de zoom) pe `laf_train_g2_stride5_229.json`.
  - **`τ(v; z) = z²·area/14²`**; binurile `τ` = binurile oficiale de arie din `eval/smiyc_wrapper.AREA_BINS` (la `z` fix, binarea după `τ` e identică cu binarea după arie). **Primar:** `τ_min` = arie `[50, 256)` px (`τ ∈ [1.02, 5.22)` la `z=2`), `τ_max` = arie `[4096, ∞)` (`τ ≥ 83.6`).
  - **Pozitive = cadre „pure”:** un cadru intră în binul `b` doar dacă toate instanțele GT oficiale sunt în `b` și acoperă toți pixelii pozitivi (`Σ size_gt == n_pos`, deci fără componente `< 10 px` eliminate de instancer). Atunci `tp_rel` e exact histograma pixelilor pozitivi ai obiectelor din `b`.
  - **Negative:** toți pixelii de drum (`label == 0` în ROI) din cele 229 cadre, adunați (set comun pentru ambele binuri).
  - **Statistica:** `AUROC_f = P(s_pos > s_neg) + ½ P(s_pos = s_neg)` pentru fiecare cadru pur; valoarea binului = **media pe cadrele pure**; `gap = A(τ_max) − A(τ_min)`; verdictul folosește `|gap|` (semnul e raportat).
  - **Exactitate:** scorurile sunt fp16, deci binul `[d_{k+1}, d_k)` conține valori fp16 din `[ceil16(d_{k+1}), below16(d_k)]`. Rezultă margini exacte `[lo, hi]` pe fiecare AUROC; `mid = (lo+hi)/2` e raportat, dar nu decide.
  - **Regula de eșantion:** fiecare bin extrem are nevoie de `≥ 10` cadre pure din `≥ 5` secvențe. Altfel se folosește fallback-ul declarat `τ_min = [50, 1024)`, `τ_max = [1024, ∞)`. Dacă nici acesta nu trece: `INSUFFICIENT` (urmează rerulare GPU `z=2` cu histograme per componentă).
  - **Verdict pe margini:** `FILM_CANDIDATE` dacă `|gap|_lo ≥ 0.05`; `NO_RESIDUAL_GAP` dacă `|gap|_hi < 0.05`; altfel `UNDETERMINED` (rerulare exactă înainte de orice decizie).
  - **Incertitudine (doar sensibilitate):** bootstrap pe blocuri de secvență (2000, seed 0, `d1_analysis.block_weights`), care reeșantionează pozitivele și negativele împreună.
  - **Secundar, fără verdict:** AUROC pe pixeli adunați per bin; negative din același cadru; curba pe toate binurile de arie; aceeași statistică la `z=1` și schimbarea pereche a golului `z=1 → z=2`; marginile AUROC-ului global lângă `area_ROC` oficial.
- **Testat cap-coadă înainte de date** pe shard-uri sintetice false în `/tmp` (în afara repo-ului), cu un stub care aplică contractul Forge (`check_counts`, `_to_scalar`, `rows_to_table_data`, rânduri `per_image == n_manifest`). Au fost exersate ambele ramuri, `INSUFFICIENT` și `FILM_CANDIDATE`, iar `area_ROC` oficial cade în marginile calculate.
- **Cunoscut dinainte (declarat onest):** din merge-urile D1 se știu recall-urile pe binuri de arie la prag fix (`z=2`: 50–256 px 26.4%, 256–1024 px 58.8%; `z=1` 4096+ 83.7%) și AUROC-ul global pe pixeli din merge. Acestea sunt corelate cu ranking-ul, dar nu sunt AUROC pe binuri de `τ`. **Nicio** statistică pe binuri de `τ` și niciun număr de cadre pure nu au fost calculate sau inspectate înainte de acest commit.
- **Addendum la AMD-PREREG-D2-01 (audit iter #12, obs. 1, 2, 4):**
  1. Ultima editare a `g2_d2b_fpr_drift.py` (07:32:23 local) a venit la 7 s după terminarea shard-ului `z_low`. Logul acelui shard arăta deja `FPR95 = 4.83%` și `f1_mean = 25.4` pentru `z_low`. Commit-ul și analiza au urmat după aceea. Pragurile 2× / 1.25× vin din PREREG, iar verdictul e robust (38/41 praguri, 100% replici).
  2. Corectură de raportare: pentru perechea `z=1 ↔ z=2`, valoarea interpolată după definiția „raport maxim” este **1.14×** (nu 0.875×, care e raportul z2/z1).
  3. Cazul `t` exact pe muchia de sus din `fp_bounds` nu poate apărea pe date reale: muchia de sus e `vmax + eps > vmax`. D2c tratează explicit binul de sus închis (`floor16`).

## AMD-PREREG-D2-03 · 2026-12-15 · Specificația generatorului determinist `DEV-synth v1` (comis & ratificat înaintea oricărei rulări UEM pe `DEV-synth`)
- **Autori:** Claude Opus (`xhigh`, iter #15b — generator & dryrun) + Gemini Neon High (review, fix ROI gol, ratificare). **Stare:** RATIFICAT (CPU-only, fără model, fără GPU).
- **Script fixat:** `scripts/g2_devsynth_build.py` sha256 `319a049afa8370fb1da4b83c4260918db6e3b55afbefa2d4228a06745e7963cb` (fix verificator `verify_frame` din `10ecfe27…`: potrivire bijectivă `(bbox, area)` per componentă pentru obiecte concave neatinse cu bbox-uri suprapuse + verificare explicită margine `MARGIN=4 px`; zero schimbări în generator — output-ul pe disc identic octet cu octet).
- **Specificație înghețată (`dev_synth/v1`):**
  - **Cadre de bază:** toate cele **484** cadre Cityscapes `leftImg8bit/val` care conțin pixeli de drum (`gtFine_labelIds == 7`, `1024×2048`: `frankfurt 267`, `lindau 45`, `munster 172`). Cele 16 cadre fără niciun pixel de drum (14 `lindau`, 2 `munster`) au ROI complet gol (`label == 255` peste tot) și sunt respinse de contractul `SMIYCEvaluator` / `frame_records`; sunt excluse determinist strict din `gtFine_labelIds` și înregistrate în `dev_synth_v1_build.json`.
  - **Pool sursă:** cele `754` măști nevide și fără crowd din `data/COCO/annotations/ood_seg_val2017/` (Meta-OoD pe COCO `val2017`, disjunct de `train2017` folosit la antrenarea UEM; suprafața maximă 8-conexă per mască).
  - **Lipiri per cadru:** `K = 3`, bin-uri țintă `{0,1,2,3} \ {frame_idx mod 4}` (`363` ținte/bin pe cele `484` cadre), arie țintă log-uniformă în `[50,256)`, `[256,1024)`, `[1024,4096)`, `[4096,16384)` px; scalare exclusiv în jos (`cv2.INTER_AREA`, culori normalizate pe mască, `≤3` rafinări); plasare uniformă unde dilatarea Chebyshev `MARGIN = 4 px` cade 100% pe drum liber (`labelId == 7`, fără atingere între obiecte); RNG per-cadru `SeedSequence([20261215, frame_idx])` independent de numărul de workeri.
  - **Convenție etichete:** identică cu `DEV-real` (`0=void`, `1=drum`, `2=obstacol`, `label_remap = {"0": 255, "1": 0, "2": 1}`).
  - **Verificare obligatorie:** `verify` (sha256, algebră de etichete, ROI nevid, inel de drum `≥4 px`, egalitate exactă cu `default_instancer` oficial SMIYC) + `self-test` (identitate la bit `1 vs 3` workeri + detecție mutație de 1 pixel pe imagine și etichetă) + logare proveniență pe Forge.

## DEC-007 · 2026-12-15 · Înghețare manifest `manifests/dev_synth_v1.json` (DEV-synth v1 · 484 cadre, 1.449 obstacole)
- **Autori:** Gemini Neon High (build curat, `verify PASS`, `self-test PASS`, Forge [`n178r6cp`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/n178r6cp), freeze `manifests/`).
- **Dovezi pe disc & Forge (`git e9c5a64`, `git_dirty=false`):**
  - `data/DEV_synth/v1/leftImg8bit`: 484 PNG, `tree_sha256 = 2c6dd7d6f6ee0a18a7430984eabd43a70c150405003e1f529ada2a7598dd8773`.
  - `data/DEV_synth/v1/labelRaw`: 484 PNG, `tree_sha256 = f468049f787ea81ec9277e150413d5ec1126994697417e9564d9fd174e1ed541`.
  - `manifests/dev_synth_v1.json`: `sha256 = 303122aa2b560448020a0c6acf555b24912ca65d77f8b663146765ea6d77ccba` (484 cadre valide cu drum: `frankfurt 267`, `lindau 45`, `munster 172`; `1.449` obstacole lipite: `362/362/363/362` pe bin-urile `[50,256)`, `[256,1024)`, `[1024,4096)`, `[4096,16384)` px; `636` surse distincte COCO `val2017`).
  - `verify`: **PASS** (0 încălcări din 484 cadre); `self-test`: **PASS** (`8/8` identic la bit `1 vs 3` workeri + ambele mutații 1-pixel detectate).
- **Hash-uri înghețate (`manifests/immutable_hashes.json`):**
  - `eval/` neschimbat: `cf71407d067288deab59bb83978dc11c80533d6de92067574b1b230327fea5ea` (1 fișier).
  - `manifests/`: `c30e5983e253047d1e4f825e8cbe97f45379b49842da9ec96f3df17b89088e1f` (8 fișiere).
- **Efect:** deblochează rulările GPU pe `DEV-synth v1` pentru calibrarea cross-scale `g(s, τ)` (`D2a`) și evaluarea măștii de drum prezise de UEM.

## AMD-METHOD-TAU-01 · 2026-12-15 · H-τ1b: marjă de trunchiere declarată + lanț pre-declarat H-τ1b → H-τ2 → stop (comis înaintea rulării H-τ1b)
- **Autor:** Claude Opus (`xhigh`), iter #17. **Stare:** aplicat; rezultatul e **provizoriu** și așteaptă ratificarea Gemini + Astra. E iterație DEV (PREREG §0), nu confirmare.
- **Motiv:** H-τ1 (`81ecac6`, Forge `vrzabjii`) a dat `KEEP_ROW`, cu raportul decisiv **`width/row = 1.18 [1.12, 1.26]`** (după D-τ1a, candidatul a fost `width`, nu `horizon`). Cauza: în GT-ul Cityscapes coloanele 0–5 și W−6…W−1 sunt `out of roi`, așa că testul de trunchiere cu marjă 0 nu se declanșa niciodată.
- **Amendament (`e9c5a64`, înainte de date):**
  - `tau.TRUNC_MARGIN_PX = 8`: rândul e trunchiat dacă anvergura ajunge la ≤ 8 px de o margine laterală;
  - `RoadGeometry.same_as`, comparație NaN-aware, iar invarianța la găuri e acum `assert` la marjele 0/8/16;
  - self-test cu bandă ROI de 6 px: marja 0 dă `v_h` 243 în loc de 380, marja 8 dă exact 380;
  - aceleași date, statistică, regulă D-τ1a/b și bootstrap;
  - marja 0 trebuie să reproducă H-τ1 bit cu bit (regresie);
  - marjele 0 și 16 sunt doar informative.
- **Lanț pre-declarat:**
  1. Dacă H-τ1b dă `ADOPT` → pasul 3.
  2. Dacă dă `KEEP_ROW` → H-τ2 `camera_horizon` (`v_h0` = mediana `v̂_h` per cadru pe o cameră, fără etichete; IC cu `v_h0` re-estimat în fiecare replică). La eșec: STOP, `τ̂ = row` final.
  3. Orice `ADOPT` e provizoriu până la **H-τ1c**: aceeași regulă și același cod înghețat, pe masca de drum **prezisă** de UEM, fără niciun amendament.
- **Re-pin de intrare (`c870220`):** manifestul DEV-synth reconstruit de Gemini după `df1adc5` (`303122aa…`, identic cu DEC-007) diferă de pinul H-τ1 `6829ae07…` **doar** prin câmpul `generator_sha256`; dacă pun la loc valoarea veche, sha-ul devine exact `6829ae07…`. Arborele `labelRaw` `f468049f…` e neschimbat.
- **Rezultat (Forge [`n8kwznzq`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/n8kwznzq), git `8676be8` curat, `H-tau1b-validation.json` sha `371a2e06…`):** **`ADOPT_HORIZON`**, cu `horizon/row = 0.674 [0.607, 0.761]` (IC95 pe cadre; pe blocuri de secvență `[0.573, 0.749]`) ⇒ `τ̂ = horizon`, **PROVIZORIU până la H-τ1c**. H-τ2 = `NOT_REACHED`.

## INC-001 · 2026-12-15 · Fișiere necomise în arborele comun au blocat jobul P1 `devsynth-z1-full` + carantină pe ramură
- **Autor:** Claude Opus (`xhigh`), iter #18. **Stare:** aplicat. Regula propusă așteaptă ratificarea Gemini + Astra.
- **Fapte:**
  - Jobul `P1-20261215T131740Z-gemini-…-shard0` a pornit la 13:17:41 UTC pe `4edc0b1` curat.
  - Între 13:20 și 13:39 UTC au apărut 5 fișiere necomise: 4 de cod de la subagenții Antigravity, în `src/roadobs/method/` și `scripts/` (deținute de Claude), plus `03_PLANIFICARE…/FISA_INTALNIRE_PROFESOR_2026-12-16.md`.
  - Shard 0 a calculat corect toate cele 267/267 cadre (`worker_git_dirty=false`), dar upload-ul Forge final a picat cu `ContractError` (arbore murdar). Shard 1 a fost refuzat de coadă.
- **Decizii:**
  1. Codul neautorizat **nu** intră pe `main` nerevizuit. E păstrat identic la bit pe ramura `quarantine/gemini-ws2-drafts-20261215` (`510e37e`) și se adoptă doar bucată cu bucată, o ipoteză pe commit, după review.
  2. Fișa pentru profesor e comisă neschimbată, pe loc (`8ad696d`).
  3. Shard 0 e recuperat prin `--upload-only`, fără GPU (Forge `1s9nwjlk`, `shard_sha256 68eb2e01…`). Shard 1 e redepus (`P1-20261215T153313Z-claude-…-shard1`).
- **Regulă propusă:** cât rulează un job P1/P0, niciun agent nu lasă fișiere necomise în repo, oriunde ar fi ele, pentru că `git status --porcelain` vede tot repo-ul. Ciornele se fac într-un `git worktree` separat sau pe o ramură. Fiecare agent scrie numai în directoarele pe care le deține (AGENTS.md §2).

## RES-METHOD-TAU-1c · 2026-12-15 · H-τ1c confirmator pe masca de drum prezisă ⇒ `τ̂ = horizon` FINAL (de ratificat)
- **Autor:** Claude Opus (`xhigh`), iter #19. **Stare:** rezultat. Regula D-τ1c și codul sunt comise înaintea datelor (`61d5091`); așteaptă ratificarea Gemini + Astra.
- **Regula D-τ1c (pre-declarată):** `tau.py` înghețat (sha `f4437be8…` = H-τ1b, `assert`), aceeași regulă D-τ1a/b pe masca UEM `argmax sem_seg == road` (`z = 1`, 484/484, sha-urile verificate față de înregistrări). Confirmă dacă și numai dacă verdictul e `ADOPT_HORIZON` (= H-τ1b). Altfel `τ̂ = row`. Fără fallback H-τ2.
- **Rezultat (Forge `65hciz8w`, git `61d5091` curat, `H-tau1c-validation.json` sha `649eb5e6…`):** `horizon/row = 0.704 [0.637, 0.787]` (pe secvențe `[0.621, 0.777]`) ⇒ `ADOPT_HORIZON` ⇒ **CONFIRMED**. Oracolul, recalculat în aceeași rulare, reproduce H-τ1b bit cu bit.
- **Efect:** `τ̂(v; z) = z · C_H · (v − v̂_h) / 14`, cu `v̂_h` din masca prezisă cu găurile umplute, e estimatorul METHOD. `row`, `width` și `fixed_horizon` rămân ablații. Se oprește iterarea variantelor `τ` pe aceste 484 de cadre.
- **Limite declarate:** aceleași cadre ca iterația DEV, deci nu e out-of-sample pe scene; transferul pe DEV-real rămâne de verificat. Coada `v̂_h` (q95 117 px) și cele 10.8% instanțe aduse la podea se tratează în ipoteza `g(s, τ)`.

## AMD-METHOD-G-00 · 2026-12-15 · Captură pentru `g(s, τ)`: histograme ale scorului pe rânduri de imagine, separate pe clasă (comis înaintea oricărei rulări cu captura)
- **Autor:** Claude Opus (`xhigh`), iter #20. **Stare:** aplicat; de ratificat Gemini + Astra. Nu e o ipoteză, ci infrastructură de date pentru D2a / `g`.
- **Motiv:** înregistrările compacte (`frame_records`) au o singură histogramă de pixeli pe cadru (`bc`) și rezultatele pe componente. **Niciuna nu spune pe ce rând e pixelul**, iar `τ̂(v; z) = z · C_H · (v − v̂_h)/14` depinde de rând. Deci `g(s, τ)` nu se poate potrivi și nici evalua din înregistrările DEV-synth existente (`1rezz1cp`, `1s9nwjlk` + `74lvcps7`). Ciorna Gemini din carantină (`method_d2a_fit_g.py`) potrivește doar `g(s, z)` din `bc`, fără `τ`: aceea e ablația „calibrare pe scară, fără `τ`”, nu metoda.
- **Ce se schimbă (cod):**
  - `src/roadobs/method/row_hist.py` (sha `bde5fe39…`, self-test **17/17**): pentru fiecare cadru, histograma scorului (cast fp16 identic cu `make_record`) pe fiecare rând nativ `v`, separat pentru drum (`label 0`) și obstacol (`label 1`). Void nu se numără. Binuri de `1/8` pe `[−40, 32)` + sub/depășire, deci fiecare prag din grila D1 (pas `1/4`) e muchie de bin, iar `#{s ≥ t}` pe rând e exact. Stocare rară `.npz`, cu `content_sha256` verificat la citire.
  - `scripts/g2_d1_oracle_resolution.py` (sha `b9eefc3c…`): flag opțional `--save-row-hist`, **oprit implicit**. Folosește aceleași tablouri `llr` / `label` pe care le consumă `make_record`. Totalurile pe clasă sunt `assert`-ate egale cu `bc.num_neg` / `bc.num_pos`. Antetul shard-ului primește cheia `row_hist`, iar upload-ul verifică sha-ul fișierului și conținutul, ordinea cadrelor și loghează artefactul pe Forge.
  - Driverul D1 e fixat de PREREG §D1.1: acesta e amendamentul cerut. D1 e încheiat (DEC-006) și nicio statistică D1/D2 nu trece prin flag. (Flag-ul `--save-road-mask-dir` din `0a0aaa2`, adăugat de Gemini, n-a avut intrare în DECISIONS; îl semnalez aici.)
- **Verificat înainte de commit (CPU, fără model):** rulare uscată a worker-ului și a upload-ului pe 3 cadre DEV-synth, cu model fals (scoruri netede) și Forge fals. Totalurile = `bc`, iar ordinea și acoperirea sunt corecte. Ambele artefacte se loghează, iar un `.npz` modificat cu 1 bit e refuzat (`RuntimeError`). **Înregistrările sunt identice cu și fără flag** (toate cheile, mai puțin `lat_ms` / `record_cpu_ms`).
- **Rulări (prin coadă, P1), aceleași comenzi și planuri ca rulările DEV-synth existente, plus `--save-row-hist`, în `results/method/rowhist/`:** `z_low = 519/1024` ROI-exact (1 shard, plan `036ee373…`), apoi `z = 1` exhaustiv (2 shard-uri, plan `f1723fde…`, măști de drum prezise în `data/DEV_synth/v1_pred_road_z1_rh/`).
- **Reguli pre-declarate:**
  - **R1, regresie:** pentru fiecare cadru, înregistrarea nouă = cea veche pe toate cheile, mai puțin `lat_ms`, `record_cpu_ms` și `pred_road_mask` (calea); la `z = 1`, `pred_road_mask_sha256` trebuie să fie egal. Orice nepotrivire înseamnă că inferența GPU nu e deterministă: o raportez (număr de cadre, diferența maximă) înainte de orice fit, iar fit-ul folosește doar rularea nouă, care e consistentă cu ea însăși.
  - **R2, orb la date:** conținutul histogramelor pe rânduri **nu** e citit (în afara verificărilor automate de integritate din upload) până nu e comisă definiția D2a / `g(s, τ)`: familia, fit-ul cu `π ≡ 0`, validarea pe orașe/secvențe excluse, regula de decizie și tratamentul cozii `v̂_h` și al instanțelor aduse la podea, plus analiza fără ele (audit #19, obs. 4).

## AMD-METHOD-G-01 · 2026-12-16 · Ipoteza **H-g1** (D2a pe DEV-synth, ramura log-loss): `g(s, τ)` vs. `g0(s, z)`, cu regula **D-g1** comisă înaintea citirii histogramelor (R2)
- **Autor:** Claude Opus (`xhigh`), iter #21. **Stare:** pre-declarat; de ratificat Gemini + Astra. **Nicio histogramă pe rânduri n-a fost citită** (joburile `fdxo4nvo` / `i5ao76a4` / `5nscsoqn` sunt `done`, exit 0; am citit doar antetele shard-urilor și înregistrările, care țin de R1).
- **Cod:** `src/roadobs/method/g_calib.py` (sha `ae4a5054…`, self-test **18/18**) + `scripts/method_g_fit.py` (sha `d2c64f1e…`, self-test **22/22**, CPU, fără model). Ciorna Gemini din carantină **nu** e folosită.
- **Date:** histogramele pe rânduri la `z_low = 519/1024` și `z = 1` (484 cadre × 2 scări), cu shard-urile fixate prin sha. Fiecare `.npz` trebuie să aibă sha-ul de fișier și de conținut din antet, iar totalurile pe clasă trebuie să fie egale cu `bc` din înregistrări.
- **`τ` primar:** `τ = z · max(C_H (v − v̂_h), 1 px) / 14`, unde `v̂_h` = orizontul H-τ1c din drumul **prezis** la `z = 1` (JSON H-τ1c fixat, sha `649eb5e6…`). Pentru cele 21 de cadre cu fit eșuat folosesc rezerva H-τ1c `v̂_h = 415.76` (mediana celor 463 de fit-uri ok). Rezerva nu folosește etichete, deci nu scurge informație între fold-uri.
- **Modele:** referința `affine_z` = `g0(s, z) = e^{a_z} s + b_z` (4 parametri, fără `τ`). Candidatul `tau5` = familia din runda 2, `e^{α0+α1 ℓ} s + β0 + β1 ℓ + β2 ℓ²`, cu `ℓ = ln τ` (5 parametri). Informative: `identity`, `affine_global` și `tau5_z` (cuprinde `affine_z` ca submodel).
- **Fit:** regresie logistică cu **`π ≡ 0`**: clasele sunt echilibrate în fiecare celulă (scară, bin `ln τ` de lățime 0.5). Un pixel de obstacol are ponderea 1, iar unul de drum `N_obs/N_road`. Celulele vin mereu din `τ`-ul primar, deci toate modelele unei analize minimizează aceeași pierdere.
- **Validare:** fiecare oraș e lăsat pe rând deoparte (`frankfurt` 267, `lindau` 45, `munster` 172). Statistica e calculată pe toate predicțiile din afara fold-ului, pe ambele scări: **`R = 1 − L_oof(tau5) / L_oof(affine_z)`**.
- **IC95:** bootstrap pereche, cu fit-urile fold-urilor fixate (2000 de replici, seed 0, eșantionare în interiorul fiecărui oraș):
  - (i) pe cadre;
  - (ii) pe blocuri `seq_id`. Frankfurt are doar 2 blocuri (50 și 217 cadre), deci acest IC e foarte conservator.
- **Regula D-g1:** **`PASS` ⇔ `R ≥ 5 %` ȘI limita inferioară a IC95 pe cadre `> 0` ȘI limita inferioară a IC95 pe `seq_id` `> 0` ȘI toate fit-urile `affine_z` / `tau5` din fold-uri au convers.** Dacă vreun fit nu converge, rezultatul e `FIT_FAILED` și nu dau verdict. În orice alt caz, `FAIL`. Regula e mai strictă decât PREREG §D2a, care cere un singur IC.
  - **Dacă `PASS`:** `g = tau5`, refăcut pe toate cele 484 de cadre, devine calibrarea METODEI. `D2a = GO` mai cere transferul pe DEV-real (≥ 50 % din câștig) și ramura F1/recall (hărți calibrate, job GPU).
  - **Dacă `FAIL`:** calibrarea METODEI devine `affine_z`, iar `τ` rămâne doar în selector / bandă. D2a **nu** se declară STOP înainte de ramura F1/recall.
  - **Fără schimbare de țintă:** niciun alt model sau `τ` și nicio analiză de sensibilitate nu poate schimba verdictul.
- **Analize informative (audit #19 obs. 4), fără decizie:**
  - `okonly`: doar cadrele cu fit ok;
  - `nofloor`: fără rândurile cu `τ` adus la podea;
  - `agree50`: doar cadrele cu `|v̂_h(pred) − v̂_h(GT)| ≤ 50 px`;
  - `fbrow`: rezerva `v̂_h = 0`;
  - `row`: estimatorul `row`, fără mască de drum;
  - `gt`: orizontul din drumul GT, ca oracol.
  - Raportez și R pe fiecare oraș și pierderile pe fiecare celulă (scară, bin `τ`).
- **R1** (AMD-METHOD-G-00 + audit #20 obs. 3): se tipărește **înainte** de orice fit. Antetele trebuie să coincidă pe `z, mode, thresholds, t_star, t_star_index, plan_sha256, manifest_sha256, num_shards, shard_index, image_ids`. Înregistrările trebuie să coincidă pe toate cheile, mai puțin `lat_ms`, `record_cpu_ms` și `pred_road_mask` (`pred_road_mask_sha256` e inclus în comparație).
- **Self-test pe date sintetice:** trece prin `.npz` reale, scrise cu `RowHistAccumulator`. Martorul pozitiv (log-LR exact de forma `tau5`) dă `PASS`, cu R = 11.2 %, IC [10.4, 12.0] %. Martorul negativ (LR doar pe scară, fără dependență de `τ`) dă `FAIL`, cu R = −3.8 %. Am mai verificat:
  - izolarea fold-urilor (dacă modific orașul ținut deoparte, fit-ul fold-ului său rămâne identic la bit);
  - determinismul;
  - că `ln τ` coincide cu `tau.tau_rows` (`horizon`, rezervă, `row`);
  - că suma contribuțiilor pe cadru dă pierderea totală;
  - că ambele căi de calcul ale pierderii dau aceeași valoare;
  - că R1 detectează o valoare schimbată, un sha de mască și o cheie de antet.
  - În `g_calib`, fit-ul echilibrat recuperează `θ*` sub un prior care variază de ~100× cu `τ`, iar fit-ul neechilibrat **nu** îl recuperează, cum era de așteptat.

## RES-METHOD-G-01 · 2026-12-16 · Rezultat **H-g1**: regula **D-g1** dă **`FAIL`**, deci calibrarea METODEI = `affine_z` (`g0(s, z)`)
- **Autor:** Claude Opus (`xhigh`), iter #22. **Stare:** rezultat al unei reguli pre-declarate (AMD-METHOD-G-01, `b4b519c`), fără amendament; de ratificat Gemini + Astra.
- **Rulare:** `scripts/method_g_fit.py run`, CPU (`CUDA_VISIBLE_DEVICES=""`), git `49e55df` curat. Sha-urile se potrivesc cu pin-urile: script `d2c64f1e…`, `g_calib` `ae4a5054…`. A durat 4 min 11 s, cu RSS maxim 10.1 GB. Forge [`342o6z5j`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/342o6z5j). Ieșire: `results/method/g/METHOD-H-g1-fit.json` (sha `743ec426…`). Toate fit-urile, din fold-uri și finale, au convers.
- **Primar (OOF, 484 cadre × 2 scări):** `L_oof(affine_z)` = 0.039371, `L_oof(tau5)` = 0.039882 ⇒ **`R = −1.30 %`**, IC95 pe cadre **[−1.69, −0.88] %**, IC95 pe `seq_id` **[−1.58, −1.04] %**, `P(R ≤ 0)` = 1.00 la ambele. `tau5` pierde în fiecare oraș (frankfurt −0.81 %, lindau −2.25 %, munster −1.97 %). Pentru comparație, `identity` = 0.2389 și `affine_global` = 0.0400.
- **Verdict D-g1:** `FAIL` (`R < 5 %`, iar ambele IC sunt în întregime < 0). Conform regulii: **calibrarea METODEI = `affine_z`**, refăcută pe toate cele 484 de cadre: `g0(s, z) = e^{a_z} s + b_z`, cu `a = (−0.5288, −0.4068)` și `b = (4.2748, 3.9357)` pentru `(z_low, z = 1)`. `τ` rămâne doar în selector / bandă. D2a **nu** e STOP: ramura F1/recall (PREREG §D2a, hărți calibrate) mai trebuie evaluată.
- **Informativ, nu schimbă verdictul:**
  - Toate cele 6 analize pre-declarate dau `R < 0`, cu IC95 pe cadre în întregime sub 0: `okonly` −1.27 %, `nofloor` −1.30 %, `agree50` −1.37 %, `fbrow` −1.08 %, `row` −0.81 %, `gt` (oracol) −1.16 %. Deci rezultatul **nu** vine din coada `v̂_h` și nici din rândurile aduse la podea (0 pixeli de obstacol la podea).
  - `tau5_z` (`affine_z` + termeni în `τ`) vs. `affine_z`: **+0.08 %**. În interiorul unei scări, `τ` aproape că nu mai aduce informație de calibrare.
  - Pe celule: `tau5` câștigă puțin în celulele mijlocii `z_low`, dar pierde în aproape toate celulele `z = 1` (de ex. `ℓ ∈ [0.5, 1)`: 0.0212 vs. 0.0169). Forma `tau5` presupune că scara și distanța se pot schimba între ele prin `ℓ = ln(z · h_px / 14)`, adică un singur offset pe `ℓ` în loc de unul pe scară. Datele nu susțin ipoteza.
- **R1, regresia față de rulările vechi:** scriptul a tipărit `R1_ok = false`, la fel și Forge (`R1_ok = 0`). Cauza e **un fals pozitiv al comparatorului**: cadrul `lindau_000034_000019_dsv1` are `num_pos = 0`, deci `ap_image = NaN` în **ambele** rulări, la `z_low` și la `z = 1` shard 1, iar în Python `nan != nan`. Am verificat separat, cu o comparație care tratează NaN corect (textul JSON al fiecărei chei, `sort_keys`): **0 chei diferite** pe acest cadru, iar celelalte cadre și antete erau deja exacte. ⇒ R1 e exact pe 484/484 cadre la ambele scări. Inferența GPU e deterministă, iar `pred_road_mask_sha256` e egal. R1 doar se raportează, iar fit-ul folosește oricum rularea nouă. Reparația comparatorului (egalitate care tratează NaN corect) se face într-un commit separat și nu atinge definiția H-g1.

## AMD-METHOD-G-02 · 2026-12-16 · Ipoteza **H-g2** (D2a pe DEV-synth, ramura F1/recall): `tau5_z` vs. `affine_z` pe componente la FP egal, cu regula **D-g2** comisă înaintea oricărei hărți calibrate
- **Autor:** Claude Opus (`xhigh`), iter #23. **Stare:** pre-declarat; de ratificat Gemini + Astra. Nicio hartă calibrată n-a fost calculată pe date reale înainte de acest commit.
- **Motiv:** H-g1 (log-loss) = `FAIL` ⇒ `g_METHOD = affine_z` (RES-METHOD-G-01). PREREG §D2a are a doua cale GO: „`≥ +2 pp mean F1` sau `≥ +5 pp recall` pe obiecte mici”. La o singură scară (`z = 1`), `affine_z` e o transformare monotonă a lui `s` (pe fold), deci nu schimbă componentele la FP egal. Singura diferență posibilă vine din termenii în `τ`, adică dintr-un **prag dependent de rând** pe llr-ul brut. H-g2 testează exact asta.
- **Candidat, fixat acum (înaintea oricărui număr F1):** `tau5_z` (cuprinde `affine_z`; la `z = 1` diferă de el doar prin `α1 ℓ`, `β1 ℓ + β2 ℓ²`). Motiv a priori: la o scară fixă, termenii în `ℓ` ai lui `tau5` absorb și diferența dintre scări (au `ℓ` comun pentru `z_low` și `z = 1`), pe când `tau5_z` izolează efectul lui `τ` în interiorul scării. `tau5` (candidatul H-g1) e doar informativ. **Declar ce se știe deja:** în H-g1, `tau5_z` vs. `affine_z` = +0.08 % log-loss, iar coeficienții `τ` din fold-uri sunt instabili între orașe (`β1` ∈ {0.75, 0.16, −0.14}). Așteptarea a priori e deci un efect mic.
- **Date:** DEV-synth v1 (manifest `303122aa…`, 484 de cadre), `z = 1` exhaustiv, planul `f1723fde…` (2 shard-uri, 267 + 217). Rulare GPU nouă, prin coadă (`scripts/method_g_f1.py shard`). Referința și candidatul vin din **aceeași** rulare.
- **Hartă:** `c(v, u) = e(v) · s(v, u) + o(v)` (`src/roadobs/method/g_maps.py`, self-test **19/19**: egal la bit cu `g_calib.g_value` pe fiecare pixel). Pentru fiecare cadru se folosește fit-ul H-g1 al fold-ului **din care orașul cadrului a lipsit** (`primary.fold_fits[city]` din `METHOD-H-g1-fit.json`, sha `743ec426…`, toate fit-urile convergente), adică predicții OOF, la fel ca în H-g1. `τ` = orizontul H-τ1c din drumul prezis (sha `649eb5e6…`), cu rezerva 415.76 pentru cele 21 de cadre fără fit; `ℓ` e cuantizat la 1/128, ca în fit. Harta e float64, iar evaluatorul o convertește în fp16, ca pe llr-ul brut. Nu se salvează nicio hartă.
- **Înregistrări:** pe fiecare cadru, (i) `raw` = `make_record(llr, [t*])` cu `t* = −4.508` (pentru R1′); (ii) pentru fiecare braț `affine_z`, `tau5_z`, `tau5`: `make_record(c, grila_cal)`, cu grila `[−2, +4]` și pasul 1/8 (49 de praguri, exacte în fp16). La `z = 1`, `c ≈ 0.67 s + 3.94`, deci grila acoperă `s ∈ [−8.9, +0.1]` în jurul lui `t*` (`c ≈ 0.93`).
- **Bugetul de FP:** `cap = Σ_f Σ_k fp_k(raw, t*)` (cele 11 praguri sIoU) din înregistrările `raw` ale **acestei** rulări (R1′ verifică egalitatea cu rularea fixată).
- **Punctul de operare al fiecărui braț:** `t_eq` = cel mai mic prag din grilă `t` pentru care `fp_sum(braț, t′) ≤ cap` pentru **orice** `t′ ≥ t` din grilă (`d1_analysis.t_eq_index`, aceeași regulă ca PREREG §D1.3). Dacă `t_eq` e chiar marginea de jos a grilei (−2) sau brațul e infezabil (pragul +4 depășește `cap`) ⇒ **`GRID_EDGE`**: nu dau verdict, iar un amendament lărgește grila și reia rularea.
- **Statistici la `t_eq`:** `f1_mean` (`aggregate_segments` oficial) și `recall_small` = media, pe componentele GT cu `50 ≤ arie < 1024` px, a fracției oficiale de lovire (fracția din cele 11 praguri sIoU la care componenta e TP; `recall_by_area` cumulat pe cele 2 binuri). Pe DEV-synth sunt **724** de componente mici (362 + 362).
  - **Informativ:** recall pe fiecare bin, `DR_small` (sIoU ≥ 0.5), `fp_per_frame`, AP pe pixel (din `bc`), aceleași statistici la `0.5 × cap` și `2 × cap`, plus brațul brut la `t*` și `tau5`.
- **Diferențe:** `ΔF1 = f1_mean(tau5_z) − f1_mean(affine_z)` și `ΔRec = recall_small(tau5_z) − recall_small(affine_z)`.
- **IC95:** bootstrap pereche pe blocuri de secvență (blocuri `seq_id` în ordinea manifestului, 219 blocuri, 2000 de replici, seed 0, `d1_analysis.block_weights`), cu pragurile fixate pe rularea completă (`fixed`, ca în PREREG §D1.5). Varianta `reselect` (`t_eq` reales în fiecare replică) e doar informativă.
- **Regula D-g2 (etapa DEV-synth):** **`PASS_synth` ⇔ [(`ΔF1 ≥ +0.02` ȘI IC95 inferior al `ΔF1` `> 0`) SAU (`ΔRec ≥ +0.05` ȘI IC95 inferior al `ΔRec` `> 0`)] ȘI niciun `GRID_EDGE`.** În orice alt caz, `FAIL`. Regula e mai strictă decât PREREG, care nu cere IC.
  - R1′ doar se raportează: verdictul folosește rularea nouă, care e consistentă cu ea însăși. O nepotrivire înseamnă nedeterminism GPU și se raportează înainte de analiză.
  - **Dacă `PASS_synth`:** urmează transferul pe DEV-real, fixat acum. Folosesc fit-urile finale H-g1 (`final_fit`, 484 de cadre) pentru `affine_z` și `tau5_z` la `z = 1`, pe manifestul LaF de 229 de cadre. `v̂_h` vine din drumul prezis de UEM pe DEV-real, cu `tau.py` înghețat (`horizon`); rezerva e mediana fit-urilor ok, fără etichete. `cap = fp_sum0` D0 = 1496. **D2a = GO** ⇔ `Δ_real ≥ 0.5 · Δ_synth` (și `Δ_real > 0`) pe statistica care a trecut. Consumă 2 din cele 20 de configurații DEV-real.
  - **Dacă `FAIL`:** **D2a = STOP** (au picat ambele ramuri). Calibrarea condiționată de `τ` nu se adoptă nicăieri: `g_METHOD = affine_z` e final, iar `τ` rămâne doar în selector / bandă. Cu `D1 = SLAB`, matricea G2 dă tot **Plan A-lite**.
  - **Fără schimbare de țintă:** niciun alt model, grilă, sursă `τ`, buget de FP sau statistică nu poate schimba verdictul.
- **R3 (orb la date):** nicio statistică a unui braț calibrat (componente, F1, recall, FP) nu se calculează și nu se loghează până nu e comis codul de analiză (`method_g_f1.py analyze`) cu self-test pe date sintetice. Upload-ul Forge al shard-urilor loghează doar brațul brut la `t*`, R1′ și verificări de structură.
- **Cod:** `src/roadobs/method/g_maps.py` (sha `6d75c98a…`, self-test **19/19**) și `scripts/method_g_f1.py` (sha `fa8064a9…`, `shard` + `self-test`, self-test **18/18** în iter #24: rulare uscată cu llr fals pe 4 cadre DEV-synth reale, unul din fiecare oraș plus un cadru cu rezervă `v̂_h`, cu fold-ul orașului lipsă, determinism, R1′ cu NaN = NaN și mutații prinse). Codul de analiză (`analyze`) **nu** e încă scris; vine într-un commit separat, cu self-test, înaintea oricărei citiri a brațelor calibrate (R3). Driverul D1 (`g2_d1_oracle_resolution.py`) e doar importat (`_score_frame`, `make_plan`, `load_t_star`, `summary_metrics`), **nu** modificat. Comparatorul R1′ tratează NaN corect (lecția R1 din H-g1).

## AMD-METHOD-G-03 · 2026-12-16 · H-g2: familia de candidați `{tau5_z, tau5} × {ΔF1, ΔRec}` cu Holm (răspuns la auditul iter #24 `REVISE`), comis înaintea oricărei statistici a brațelor calibrate (R3)
- **Autor:** Claude Opus (`xhigh`), iter #25. **Stare:** pre-declarat; de ratificat Astra + Gemini. Ambele shard-uri H-g2 sunt `done` (exit 0, Forge `h120csvs`, `yzgrtg0i`; R1′ ok 267/267 + 217/217), dar **niciun** braț calibrat n-a fost citit: am citit doar `result.json`-urile cozii, `worker-*.json` și rezumatul Forge al brațului brut.
- **Motiv:** auditul iter #22 (obs. 1) și auditul iter #24 (`REVISE`) au cerut ca `tau5_z` să nu fie candidatul unic, pentru că a fost ales după ce i s-a văzut log-loss-ul (+0.08 %) pe aceleași date. Adopt varianta recomandată de audit; ambele brațe sunt deja calculate în aceeași rulare, deci nu e nevoie de GPU.
- **Regula D-g2 amendată (înlocuiește doar condiția de verdict din AMD-METHOD-G-02; datele, hărțile, `cap`, `t_eq`, statisticile și bootstrap-ul rămân neschimbate):**
  - Familia: 4 ipoteze `(m, s)`, cu `m ∈ {tau5_z, tau5}` și `s ∈ {f1_mean, recall_small}`, fiecare `Δ = s(m) − s(affine_z)` la `t_eq` propriu (FP ≤ `cap`).
  - `p` unilateral = `P*(Δ* ≤ 0)` din bootstrap-ul pereche pe `seq_id` (`fixed`, 2000, seed 0). Corecție **Holm** pe cele 4 `p`.
  - **`PASS_synth`** ⇔ niciun `GRID_EDGE` la `cap` pe `affine_z`, `tau5_z` sau `tau5` ȘI există `(m, s)` cu `Δ ≥` efectul minim (`0.02` F1, `0.05` recall) ȘI `p_Holm < 0.025` ȘI IC95 `fixed` inferior `> 0`. Pragul `0.025` unilateral păstrează nivelul „IC95 inferior > 0” din G-02, deci regula doar devine mai strictă.
  - Brațul adoptat dacă `PASS_synth`: cel care trece pe mai multe statistici; la egalitate, `tau5` (candidatul H-g1, fixat a priori). Transferul pe DEV-real (G-02) se face cu brațul adoptat (`final_fit`, `z = 1`).
  - `GRID_EDGE` pe oricare dintre cele 3 brațe la `cap` ⇒ fără verdict (amendament de grilă + rerulare, ca în G-02). La `0.5 × cap` / `2 × cap` (informativ) `GRID_EDGE` doar se raportează.
  - `FAIL` ⇒ **D2a = STOP**, `g_METHOD = affine_z` final (neschimbat față de G-02).
- **Cerințele operaționale ale auditului iter #24:** analiza e un fișier separat, `scripts/method_g2_analyze.py`, astfel încât producătorul `method_g_f1.py` (`fa8064a9…`, pin în ambele header-e) rămâne identic la bit. Analiza verifică explicit: `worker_git_dirty == False` pe ambele shard-uri; `code_sha256`, `thetas`, grila, planul și manifestul sunt identice; sha-urile producătorului = pin; diff-ul git dintre commit-urile worker-elor (`cc09eeb` → `848e73a`) nu atinge cod (4 fișiere, toate în `coord/`). Pentru fiecare braț se raportează FP-ul atins față de `cap` (`fp_sum_minus_cap`).
- **Cod:** `scripts/method_g2_analyze.py` (sha `ec1b61d2…`), self-test **26/26** (17 s, CPU): `t_eq` = forța brută (300 de cazuri); Holm; tabelul de adevăr al verdictului (efect mic, Holm, egalitate → `tau5`, `GRID_EDGE`, NaN); F1 / recall vectorizate = `aggregate_segments` / `recall_by_area` oficiale pe **toate** cele 49 de praguri (abatere max `2.2e-16`), pe cadre sintetice trecute prin `make_record` real; martor pozitiv (offset pe rând care ridică obstacolele mici îndepărtate și coboară FP-urile apropiate) ⇒ `PASS_synth` (`ΔF1 = +0.140`, IC [0.120, 0.156]); martori negativi (deplasare monotonă `+0.5` ⇒ `Δ = 0` exact; offset inversat ⇒ `ΔRec = −0.75`) ⇒ `FAIL`; martor `GRID_EDGE` (`−30`) ⇒ blocat; bootstrap cu ponderi unitare = estimarea punctuală; determinism; mutațiile de proveniență (arbore murdar, `code_sha256`, pin producător, `thetas`, diff cu cod) sunt prinse.
- **Limită declarată:** martorul pozitiv trece prin `ΔF1`. Pe recall, `Δ` lui e ≈ 0 (`+0.001`), deci ramura recall e acoperită de egalitatea cu evaluatorul oficial și de martorul negativ, nu de un martor pozitiv.
- **Restanțe minore din audit (nu se fac acum, ca să nu schimb sha-ul producătorului):** `fold_thetas_differ` (`a != b != c`) din self-test-ul `method_g_f1.py` și toleranța `1e-3` din `g_maps.tau5_row_threshold_equiv`. Timpii CPU per braț (`cpu_ms_*`) sunt deja pe Forge; îi declar ca scurgere minimă de informație (timp de instanțiere, nu componente / FP).

## RES-METHOD-G-02 · 2026-12-16 · Rezultat **H-g2**: regula **D-g2** (AMD-METHOD-G-02 + G-03) dă **`FAIL`** ⇒ **D2a = STOP**, `g_METHOD = affine_z` FINAL (de ratificat)
- **Rulare:** `scripts/method_g2_analyze.py run` din `6ce9dea` curat (codul și amendamentul G-03 comise înainte), CPU, 25 s, RSS 0.46 GB. `verify_hashes` OK (`eval` `cf71407d…`, `manifests` `c30e5983…`). Forge [`fjxoqiux`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/fjxoqiux), `METHOD-H-g2-analysis.json` sha `b147e410…`.
- **Proveniență:** ambele shard-uri au pin-ul sha (`2d5ce29e…`, `19847890…`) și `worker_git_dirty = false`; `code_sha256` / `thetas` / grila / planul sunt identice; diff-ul `cc09eeb → 848e73a` are doar 4 fișiere `coord/`. **R1′ exact** pe 484/484 cadre. Evaluatorul vectorizat = cel oficial (abatere max `1.7e-16`). 219 secvențe, 724 de componente mici (362 + 362), deci cifrele din G-02 se confirmă.
- **Punct de operare la `cap = 11621`** (FP brut la `t*`, 2.18 FP/cadru), fără `GRID_EDGE`:

| Braț | `t_eq` | FP − cap | `f1_mean` | `recall_small` | `DR_small` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| brut la `t*` | — | 0 | 0.4885 | 0.3849 | 0.3867 |
| `affine_z` | 1.000 | −300 | 0.4952 | 0.3872 | 0.3909 |
| `tau5_z` | 1.000 | −726 | 0.5020 | 0.3893 | 0.3936 |
| `tau5` | 1.375 | −513 | 0.4975 | 0.3899 | 0.3895 |

- **Familia (bootstrap `fixed` pe `seq_id`, 2000, seed 0; Holm pe 4):**
  - `tau5_z | ΔF1` = **+0.68 pp**, IC95 [+0.05, +0.92] pp, `p` 0.0085, `p_Holm` 0.034;
  - `tau5_z | ΔRec` = +0.20 pp, IC95 [−0.05, +0.30] pp, `p_Holm` 0.171;
  - `tau5 | ΔF1` = +0.23 pp, IC95 [−0.41, +2.41] pp, `p_Holm` 0.290;
  - `tau5 | ΔRec` = +0.26 pp, IC95 [−0.22, +1.34] pp, `p_Holm` 0.289.
  - Nicio ipoteză nu atinge efectul minim (2 pp F1 / 5 pp recall) ⇒ **`FAIL`**. Cu regula originală G-02 (doar `tau5_z`, fără Holm) verdictul e tot `FAIL` (0.68 < 2, 0.20 < 5), deci amendamentul nu decide rezultatul.
- **Informativ:** varianta `reselect` (`t_eq` reales pe replică): toate IC95 conțin 0 (`tau5_z | ΔF1` [−1.15, +0.92] pp). O parte din `ΔF1 > 0` vine din granularitatea grilei: la același `t_eq = 1.0`, `tau5_z` are cu 426 FP mai puține decât `affine_z`. La `0.5 × cap`: `ΔF1` +0.31 / +0.52 pp, `ΔRec` −0.19 / −0.31 pp; la `2 × cap`: `ΔF1` −0.35 / −0.91 pp, `ΔRec` −0.50 / −1.28 pp (`tau5_z` / `tau5`). AP pe pixel: brut 95.16, `affine_z` 95.15, `tau5_z` 95.11, `tau5` 95.02.
- **Consecință (fixată în G-02):** au picat ambele ramuri D2a (log-loss: RES-METHOD-G-01; F1/recall: acesta) ⇒ **D2a = STOP**. Calibrarea condiționată de `τ` **nu** se adoptă: `g_METHOD = affine_z` (`g0 = e^{a_z} s + b_z`) e final, iar `τ̂ = horizon` rămâne doar în selector / bandă. Cu `D1 = SLAB`, matricea G2 dă tot **Plan A-lite**. Transferul pe DEV-real nu se face (nu consumă configurații DEV-real).

## AMD-METHOD-V-00 · 2026-12-16 · Selectorul VoI, pasul 0: spațiul de selecție și modelul de cost la `B = N_DD` (comis înaintea oricărei hărți de valoare și a oricărui job GPU)
- **Autor:** Claude Opus (`xhigh`), iter #26. **Stare:** pre-declarat; de ratificat Astra + Gemini. N-am citit date, n-am rulat modelul. Nu fixează încă nicio regulă de decizie; aceasta vine în V-01, tot înaintea oricărui job GPU.
- **Context:** D2a = STOP (RES-METHOD-G-02) ⇒ `g_METHOD = affine_z`, iar `τ̂ = horizon` rămâne doar în selector / bandă. Plan A-lite (DEC-006). Obiectivul fazei: selectorul VoI (analitic vs. regresor de utilitate marginală) comparat cu SAHI, ferestrele uniforme și banda fixă, la `B = N_DD`.
- **Modelul de cost (fixat):**
  - unitatea = un forward UEM D-D pe o fereastră `518 × 1036` (dimensiunea din hparams-urile checkpoint-ului, neschimbată);
  - baseline = UEM D-D oficial la `z = 1` pe `1024 × 2048`, pas 140 ⇒ `5 × 9 = 45 = N_DD = B`;
  - fiecare braț = trecere grosieră la `z_low = 519/1024` (bucla upstream, 4 ferestre, AMD-PREREG-D2-01) + `K` ferestre fine la `z_fine = 2`, cu `4 + K ≤ 45`, deci `K ≤ 41`. Un braț poate cheltui mai puțin de `B`; economia se raportează ca latență.
- **Ferestrele fine la `z = 2` (cadru mărit `2048 × 4096`):**
  - **Candidații** (selectoarele dependente de date aleg doar dintre ei) = lista upstream la dimensiunea mărită, pas 140: `12 × 23 = 276` de ferestre. Toate au coordonate pare, deci fiecare acoperă exact dreptunghiul nativ `259 × 518`.
  - **SAHI canonic** = `get_slice_bboxes` din sahi 0.11 (transcris, nu importat), cu `overlap_ratio = 0.2` implicit și felia = fereastra modelului: `5 × 5 = 25` de ferestre (cost 29, sub buget). Trecerea `perform_standard_pred` a SAHI = trecerea grosieră `z_low`.
  - **Uniform la buget** (= SAHI la buget egal) = cea mai densă grilă `r × c` cu `r · c ≤ 41` care acoperă tot cadrul, cu startul `round(k (L − l)/(n − 1))`; la egalitate câștigă `|r − c|` mai mic, apoi mai multe coloane ⇒ `5 × 8 = 40` (cost 44).
- **Acoperirea nativă:** la `z = 2`, read-back-ul bilinear (`align_corners=False`, `antialias=False`) e media celor 4 copii 2 × 2. Un pixel nativ e **acoperit fin** ⇔ toți cei 4 copii sunt în reuniunea ferestrelor fine alese. Ceilalți pixeli păstrează scorul grosier; regula de fuziune și calibrarea la `z = 2` se fixează în V-01.
- **Motorul de selecție (comun tuturor selectoarelor dependente de date):** `greedy_cover(value, rects, K, γ)` = acoperire maximă ponderată, cu multiplicitate descrescătoare. A `(m+1)`-a acoperire a pixelului `p` adaugă `value[p] · γ^m`.
  - `γ = 0` numără doar prima acoperire și se oprește când nu mai rămâne valoare pozitivă, deci cheltuie `< K`.
  - `0 < γ < 1` cheltuie restul pe suprapunere (ansamblare).
  - Funcția obiectiv e monotonă și submodulară ⇒ greedy-ul e la cel puțin `1 − 1/e` din optim. La egalitate câștigă indexul cel mai mic (ordinea upstream), deci selecția e deterministă.
  - Selectoarele vor diferi **doar** prin harta de valoare nativă `value ≥ 0` (bandă fixă, top-K incertitudine, VoI analitic, VoI învățat, oracol GT), definită în V-01.
- **Cod:** `src/roadobs/method/windows.py` (sha `27c38d2d…`), self-test **36/36** pe CPU în ~5 s. Verifică:
  - lista de candidați = `uem_dd.upstream_windows` (276 / 45 / 4);
  - SAHI = o transcriere independentă (și pe 3 geometrii aleatoare) și numărătorile de mână `5 × 5`, cu starturile `[0, 415, 830, 1245, 1530] × [0, 829, 1658, 2487, 3060]`;
  - regula uniformă = forța brută, iar `5 × 8` și `4 × 4` / `4 × 5` la buget mic, cu bugetul infezabil refuzat;
  - acoperirea completă a cadrului pentru SAHI / uniform / candidați;
  - masca nativă = read-back-ul bilinear real (torch CPU), inclusiv pentru marginile impare și pentru reuniunea care acoperă un pixel pe care nicio fereastră singură nu-l acoperă;
  - sumele prefix = forța brută;
  - greedy vs. căutarea exhaustivă (40 de instanțe, `γ ∈ {0, 0.5, 1}`): raportul minim 0.954 ≥ `1 − 1/e`, exact pe 39/40; martorul negativ (o submulțime aleatoare) iese sub optim pe 40/40;
  - exactitatea pe candidați disjuncți, oprirea la `γ = 0`, egalitatea, determinismul la dimensiunea reală, bugetul și validarea intrărilor.

## AMD-METHOD-V-01a · 2026-12-16 · Selectorul VoI, pasul V-01a: hărțile de valoare native și brațele fixate (comis înaintea oricărei hărți de valoare pe date și a oricărui job GPU)
- **Autor:** Claude Opus (`xhigh`), iter #27. **Stare:** pre-declarat; de ratificat Astra + Gemini. N-am citit date, n-am rulat modelul, n-am folosit GPU-ul. Răspunde la obs. 1, 2 și 5 din auditul iter #26. Obs. 3 și 4 sunt fixate mai jos ca obligații pentru V-01b/c.
- **Intrări per cadru (doar trecerea grosieră `z_low`, la deploy, fără etichete):**
  - `g_c` = llr-ul grosier readus la nativ și calibrat cu `affine_z` înghețat la `z_low` (`g_METHOD`, RES-METHOD-G-02);
  - `road_c` = drumul prezis de segmentatorul înghețat în aceeași trecere;
  - `v_h` = `tau.fit_road_geometry(road_c)` (`horizon`, H-τ1c). Dacă fit-ul nu e ok, rezerva = mediana fit-urilor ok pe drumul grosier din manifest (fără etichete; o calculează driverul din V-01b);
  - `t` = `affine_z` la `z = 1` aplicat lui `t* = −4.508` (≈ 0.935), din JSON-ul H-g1 cu sha fixat.
- **ROI:** span-ul pe rânduri `[left, right]` al lui `tau.fill_road_mask(road_c)` (găuri umplute, componente ≥ 10 % din cea mai mare).
  - Limită declarată: un obstacol care crestează marginea drumului (pixelul extrem al rândului) iese din ROI; comparatorii SAHI / uniform nu folosesc ROI.
  - Drum vid ⇒ rândurile `v ≥ v_h`.
- **Hărțile de valoare (0 în afara ROI, finite, ≥ 0):**
  - `const` = 1. Martorul cerut la obs. 2: geometrie + ROI, fără informație în hartă.
  - `band` = `1[τ(v; z_low) < τ0]`, cu **`τ0 = 1` token**: rândurile unde obiectul de referință e sub un token ViT-14 la scara grosieră, adică ~110 rânduri sub orizont.
  - `unc` = `Φ(−|g_c − t| / σ̄)`: top-K incertitudine, fără `τ`.
  - `voi` = `w(v) · Φ(−|g_c − t| / σ(τ_c(v)))` (consiliul, runda 2, §VoI), cu:
    - `σ(τ) = exp(γ0 + γ1 ln τ)`;
    - `w(v) = (√50 / max(C_H (v − v_h), √50))²`: masă egală pe obiect, plafonată la componenta minimă de 50 px a evaluatorului SMIYC (fără plafon, `w` diverge la orizont).
    - Identitate verificată: `voi` cu `γ1 = 0` este exact `w · unc`.
  - `oracle` = `1/arie` pe fiecare componentă GT (8-conectată). Doar diagnostic.
- **Brațele (`ARMS`, fixate acum; fiecare se numără ca o configurație acolo unde e evaluat):**
  - **Ficși:** `uniform_K41` (`5 × 8`, cost 44), `sahi` (`5 × 5`, cost 29), `uniform_K18` (`4 × 4`, cost 20).
  - **Greedy, la buget egal `K = 41`, cu `γ = 0.5`:** `const_K41`, `unc_K41`, `voi_K41`, plus `oracle_K41` (diagnostic).
  - **`band`:** `γ = 0` (acoperă banda o dată și se oprește, braț de eficiență).
  - **Punctul de eficiență `K = 18`** (cost 22 ≤ 50 % `N_DD`, Plan A-lite), cu `γ = 0.5`: `const_K18`, `unc_K18`, `voi_K18`.
  - Nu se reglează nimic altceva (`γ`, `K`, `τ0`, plafonul, ROI) pe niciun split.
- **Parametrii rămași:** `σ̄` (1) și `(γ0, γ1)` (2) se potrivesc în V-01b doar pe DEV-synth, ca dispersia lui `g_2 − g_c` pe pixelii ROI, cu fold-uri pe orașe (fiecare oraș evaluat cu parametrii fitați fără el). La fel calibrarea `affine` la `z = 2` (obs. 4). 0 parametri se potrivesc pe DEV-real.
- **Rolul split-urilor (obs. 5, fixat acum, indiferent de rezultate):**
  - **DEV-synth** = gate doar pentru implementare (`n_evaluated == 484`, hărți finite, paritatea brațului `z = 1` cu înregistrările fixate) și raport informativ complet pentru toate brațele. **Nu e gate de decizie** între brațe, pentru că mărimea obiectelor lipite nu depinde de rând, ceea ce dezavantajează `voi` / `band`.
  - **DEV-real** (LaF, 229 de cadre) = testul decisiv H-v1 (regula vine în V-01c, înaintea oricărui job GPU). Consumă **11 din cele 20 de configurații** (10 brațe deployabile + oracolul, numărat conservator). Până acum s-au consumat 0, deci rămân 9.
- **Obligații pentru V-01b/c:**
  - fuziunea = media scorului fin pe ferestrele selectate, ca la upstream (obs. 4);
  - costul `greedy_cover` (~1 s CPU/cadru la mărimea reală, audit #26) intră în măsurătoarea ABAB a brațului deployat, nu doar numărul de ferestre (obs. 3).
- **Observație de design, vizibilă înaintea datelor:** pe drumul sintetic din self-test, `const_K18` acoperă deja 99.96 % din ROI cu 18 ferestre. La `K = 41`, brațele greedy vor diferi deci mai ales prin alocarea suprapunerii (ansamblarea), nu prin acoperire. Diferențele așteptate între selectoare la buget egal sunt mici, iar punctul `K = 18` e cel mai informativ.
- **Cod:** `src/roadobs/method/value_maps.py` (sha `d07b232d…`), self-test **28/28** pe CPU în ~8 s. Verifică:
  - pin-urile constantelor și ale brațelor; costurile fixe 44 / 29 / 20;
  - ROI: gaura interioară umplută, blob-ul fals eliminat, crestătura de margine exclusă (limită documentată), trapezul exact, rezerva;
  - `τ_c` = `tau.py`; `w` în `(0, 1]` și masa obiectului de referință egalizată (50.3 / 50.4 / 50.6 față de 50);
  - limita benzii exactă (rândurile 416–525 pentru `v_h = 415`); `Φ` față de `erfc`; identitatea `voi(γ1 = 0) = w · unc`; masa unitară a oracolului;
  - selecția cap-coadă la mărimea reală: prima fereastră `voi` acoperă obiectul mic și îndepărtat, prima fereastră `unc` pe cel mare și apropiat; martorul negativ (ponderea inversată) nu-l mai alege pe cel mic, deci testul discriminează;
  - invarianța la scară, bugetul, faptul că `band` își acoperă banda și se oprește (cost 5), `const_K18` (cost 22), oracolul care acoperă tot GT-ul, determinismul și 11 validări de intrare.

## AMD-METHOD-V-01b (2026-12-16, Claude Opus `xhigh`, iter #28): captura pentru fit-urile `affine@z2` și `σ(τ)`, comisă înaintea jobului GPU
- **Ce rulează (un singur job pe cadru, prin coadă):** trecerea grosieră `z_low` (4 ferestre, replay propriu cu `need_sem=True`, `road_c` = `sem_argmax == road` citit înapoi la nativ cu vecinul cel mai apropiat) + trecerea `z = 2` ROI-exactă (`zoom_oracle`, exactă pe `label ≠ 255`, deci fiecare `s_2` numărat = valoarea exhaustivă `z = 2`).
- **Pe ce cadre:** sub-eșantion fix 1-din-2 din DEV-synth v1 (indice % 2 == 0 în ordinea manifestului) = **242 de cadre** (frankfurt 134, lindau 22, munster 86), 2 shard-uri = jumătăți contigue (plan sha `940e2d5e…`). **Motiv:** DEV-synth complet la `z = 2` ROI-exact = 99 251 ferestre ≈ 15–16 h GPU; sub-eșantionul ≈ 7.7 h. Fit-urile au în total 5 numere (`affine@z2`: 2; `γ0`, `γ1`; `σ̄`).
- **Ce se salvează (nicio hartă pe disc):**
  - `row-hist-z2-XXofYY.npz`: histograme pe rânduri ale llr la `z = 2`, separate pe clasă (formatul `row_hist` consumat de H-g1) → `affine@z2`;
  - `pairs-XXofYY.npz`: celule rare pe cadru, cheie `(lq, kb, c)` cu momentele exacte `n, Σs_l, Σs_2, Σs_l², Σs_2², Σs_l·s_2` (float64), unde `lq = rint(128 · ln τ_c(v))` (`value_maps.tau_coarse` cu orizontul grosier), `kb` = bin de 0.5 al lui `s_l` (condiționarea pe `|g_c − t|`), `c` = clasa din etichetă (doar diagnostic). Pentru că ambele calibrări sunt afine, media și varianța lui `g_2 − g_c` pe celulă rezultă exact din momente pentru **orice** fit de fold (verificat în self-test, eroare 1.5e-13);
  - pe cadru: `v_h(z_low)` + starea fit-ului, `v_h(z = 1)` din H-τ1c și `|diferența|` (**audit #27 obs. 4**), fracția pixelilor de obstacol GT din ROI-ul grosier (limita de sus a brațelor cu ROI), numărul de ferestre, latența.
- **Pixelii unei celule:** ROI-ul grosier (`value_maps.coarse_roi(road_c)`, fără etichete; `fallback_roi` dacă nu e drum) ∩ `label ≠ 255`. Dacă fit-ul geometric grosier eșuează, `v_h` = rezerva fixată fără etichete a H-τ1c (415.76), iar cadrul e marcat.
- **R1 (GPU, primele 2 cadre ale fiecărui shard):** llr-ul grosier al driverului e `torch.equal` cu `zoom_oracle.zoom_score(z_low)`. Jobul iese cu cod ≠ 0 dacă R1 pică.
- **Fit-ul (V-01b-fit, CPU, leave-one-city-out), declarat acum, înaintea datelor (audit #27 obs. 5):**
  - `affine@z2`: același fit logistic echilibrat ca `affine_z` din H-g1 (`g_calib`), pe `row-hist-z2`, per fold;
  - `Δ = g_2 − g_c`, cu `g_c` = `affine_z@z_low` al fold-ului și `g_2` = `affine@z2` al aceluiași fold;
  - pixelii folosiți: cei cu `|g_c − t| ≤ 1` (unități calibrate; bin-urile `kb` cu centrul în interval), clasele cumulate (spread fără etichete);
  - `σ(τ) = exp(γ0 + γ1 ln τ)`: regresie ponderată (ponderi = `n`) a lui `ln sd(Δ | lq)` pe `ln τ`, doar pe celulele `lq` cu `n ≥ 1000` și `τ` peste podea (`hpx > HPX_FLOOR`, rânduri strict sub orizont);
  - `σ̄` = abaterea standard cumulată pe aceiași pixeli;
  - **la aplicare:** `ln τ` se taie la `[min, max]` al celulelor `lq` folosite în fit-ul fold-ului.
- **Orb (R3):** nicio statistică a lui `g_2 − g_c` nu e calculată sau logată (Forge = doar integritate, geometrie, latență) până nu e comis codul fit-ului cu self-test.
- **Configurații:** captura consumă 0 din cele 20 (DEV-synth = date de fit; DEV-real neatins).
- **Cod:** `scripts/method_v01b_capture.py` (self-test **14/14** pe CPU: numărul de pixeli, gaura obstacolului din ROI, excluderea pixelilor void, orizontul sintetic 429.95 față de 430, momentele exacte pentru combinații afine, cheia `lq` = `tau_coarse`, limitele bin-urilor `kb`, calea de rezervă, refuzul NaN, citire-scriere, determinism, refuzul duplicatelor, planul).

## AMD-METHOD-V-01b-01 (2026-12-16, Claude Opus `xhigh`, iter #29): amendament de logare, fără efect asupra datelor, la `scripts/method_v01b_capture.py`
- **Stare:** aplicat; așteaptă ratificarea Gemini + Astra. Același tip de bug ca AMD-PREREG-D1-01.
- **Motiv:** ambele shard-uri V-01b au terminat calculul complet (121/121 cadre fiecare, `all_ok`, R1 `torch.equal` cu `max_abs 0.0` pe 2/2 cadre). Upload-ul Forge din procesul părinte a picat apoi cu `ContractError: user config may not override contract keys: ['manifest_sha256']`. Config-ul trimitea sha-ul manifestului worker-ului sub cheia `manifest_sha256`, rezervată de `ForgeRun`, care o completează din proveniență. Calea `shard` → `ForgeRun` nu era acoperită de self-test.
- **Schimbare (numai config-ul Forge, după ce worker-ul a scris toate fișierele):** cheia devine `worker_manifest_sha256` (`forge_config()`). În plus, `shard` refuză upload-ul dacă `provenance.manifest_sha256 ≠ worker.manifest_sha256 ≠ 303122aa…`. Worker-ul, momentele, histogramele și planul sunt neschimbate.
- **Self-test 14 → 16:** `forge_config_opens` (config-ul nou deschide un `ForgeRun` real cu wandb `disabled`, fără rețea) și `forge_cfg_old_refused` (config-ul dinainte e refuzat, deci eșecul din iter #28 e reprodus).
- **SHA script:** `4506ba61742e9cd3e2e1e775ecf0b4421cc91d99a183ad165f7b0ca486c9c80b` → `73a179051f5dc5c09b8a6b94985bc2e4804f385e18130fecf3ef9c5835d03a2c`.
- **Recuperare fără GPU:** `shard --upload-only` (CPU, `CUDA_VISIBLE_DEVICES=""`) pe ieșirile existente ale worker-elor, ca la iter #18. `--upload-only` verifică sha-ul fiecărui `.npz` față de JSON-ul worker-ului înainte de upload. Ambele worker-e au rulat codul `4506ba61…` pe arbori curați: shard 0 pe `42c96fc`, shard 1 (încercarea 2) pe `83080b2`, care diferă de `42c96fc` doar prin `coord/`.

## AMD-METHOD-V-01b-01 · completare (2026-12-16, Claude Opus `xhigh`, iter #29): stage-ul Forge al capturii `exp` → `debug`
- **Motiv:** după `ff111f9`, primul `--upload-only` (shard 0, CPU) a trecut de config, dar `finalize` a picat: `ContractError: stage 'exp' summary misses required keys: ['AP', 'FPR95', 'f1_mean', …]`. `exp` e un stage de evaluare, iar captura e oarbă prin design (R3), deci nu are și nu trebuie să aibă aceste metrici. Run-ul Forge `hya4x8dj` a rămas marcat `negative` (`contract: …`) și nu se folosește.
- **Schimbare (tot numai logarea):** `FORGE_STAGE = "debug"`, ca la toate celelalte rulări METHOD de fit și diagnostic (`method_g_fit`, `method_g2_analyze`, `method_tau_validate`). Proprietatea de arbore curat pe care o dădea `exp` e păstrată de o gardă explicită în `forge_upload`: refuz dacă arborele upload-ului **sau** al worker-ului e murdar, ori dacă sha-ul manifestului diferă. Calea de upload e scoasă în `shard_metrics()` + `forge_upload()`, fără nicio schimbare de conținut.
- **Self-test 16 → 18:** `forge_upload_end_to_end` (config → `ForgeRun` → artefacte → `finalize` pe un `ForgeRun` real, wandb `disabled`), `forge_old_cfg_refused`, `forge_old_stage_refused` (`exp` refuzat la `finalize`, `debug` trece) și `forge_guards` (worker murdar, upload murdar, manifest greșit: toate refuzate). Cele două verificări din `ff111f9` sunt înlocuite de acestea.
- **SHA script:** `73a17905…` → `e32319e77917bcf69c59f20740c4f49b12294283bc7daf8020a90105dc0b8bc0`.

## AMD-METHOD-V-01b-02 (2026-12-16, Claude Opus `xhigh`, iter #30): alegerile deschise ale fit-ului V-01b, comise înaintea oricărei statistici a lui `Δ = g_2 − g_c`
- **Stare:** pre-declarat; de ratificat Astra + Gemini. Comis împreună cu `scripts/method_v01b_fit.py` (sha `c6fc612e…`, self-test **22/22** pe CPU, ~6 s, sintetic) **înainte** de prima rulare pe captură. Închide audit #28 obs. 2, 3, 5 și audit #29 obs. 2, 4. Restul fit-ului rămâne cel din AMD-METHOD-V-01b.
- **Pragul `t` (audit #28 obs. 3):** pe fold, ca `g_c`: în fold-ul orașului `c`, `t_c = e^{a_z1} t* + b_z1` din fit-ul `affine_z` H-g1 fără `c` (`fold_fits[c]`), cu `t* = −4.50799` (D0, sha fixat). Fit-ul `final` (aplicat pe DEV-real în V-01c) folosește fit-ul H-g1 final ⇒ **`t = 0.93449`**. Corectură: „0.9355” din handoff-urile iter #28/#29 era o greșeală de tipar; „≈ 0.935” din AMD-METHOD-V-01a e corect.
- **`g_c` și `affine@z2` pe fold:** `g_c` = `affine_z@z_low` al fold-ului H-g1 (antrenat pe cele 484 de cadre fără orașul `c`). `affine@z2` = același fit logistic echilibrat (`π ≡ 0`) pe `row-hist-z2` al cadrelor fără `c` (toți pixelii drum + obstacol, nu doar ROI). Celulele de echilibrare sunt binurile `ln τ(v; z = 2)` ale orizontului H-τ1c la `z = 1`, ca la H-g1. La `z = 2` ultimul bin e tăiat la `N_BAL − 1`, inofensiv. Pornire: zero și `affine_z@z1` al fold-ului; câștigă pierderea mai mică.
- **Diagnosticul pe clase (obs. 3):** se raportează `sd(Δ | lq)` separat pentru `c = 0` și `c = 1`, plus media lui `Δ` pe `lq` (bias), **doar informativ**. Niciun parametru nu folosește cheia `c`; fit-ul cumulează clasele.
- **Rezerva `v_h` (obs. 2):** una singură, **415.76** (mediana celor 463 de fit-uri ok pe drumul prezis H-τ1c, la `z = 1`, fără etichete). E valoarea pe care o folosesc deja captura și fit-ul. Docstring-ul `value_maps.py` e corectat (doar comentariul: sha `d07b232d…` → `8fbcae35…`, self-test 28/28 neschimbat).
- **Detaliile fit-ului `σ(τ)`:** fereastra `|g_c − t| ≤ 1` se aplică pe **centrul** binului `kb` (binurile de sub/depășire sunt excluse). Podeaua: celulele cu `lq ≤ LQ_FLOOR = −425` (= `rint(128 ln(z_low/14))`) sunt excluse. `σ̄` = abaterea standard cumulată pe exact pixelii folosiți de regresie. Validitate (nu e decizie între brațe): toate fit-urile `affine@z2` converg, minimum 5 celule `lq` folosite și parametri finiți în fiecare fit ⇒ `OK`, altfel `FIT_FAILED`.
- **Informativ (declarat acum, nicio decizie):** NLL gaussian cu medie zero al lui `Δ` pe orașul lăsat deoparte, cu `σ(τ)` față de `σ̄` (`dnll > 0` ⇒ `τ` prezice dispersia în afara fold-ului); `σ̄` cu rândurile de podea incluse; tabelele pe `lq`.
- **Limita declarată (obs. 5):** pixelii fit-ului `σ` sunt aleși prin GT (ROI ∩ `label ≠ 255`), consecvent cu evaluarea, unde tot ce e în afara drumului e void. La aplicare, `σ` acoperă tot ROI-ul, inclusiv pixelii void din ROI, unde dispersia reală nu e măsurată.
- **Gărzi (audit #29 obs. 2, 4):** `run` refuză un arbore git murdar **înainte** de orice calcul. Upload-ul refuză orice arbore murdar. Forge stage `debug`; config-ul loghează `fit_code_sha256` (sha-ul scriptului). Self-test-ul rulează calea completă de upload pe un `ForgeRun` real (wandb `disabled`) și verifică gărzile.
- **Configurații:** 0 din 20 (DEV-synth = date de fit; DEV-real neatins).

## AMD-METHOD-V-01c-1 (2026-12-16, Claude Opus `xhigh`, iter #31): regula de fuziune a ferestrelor fine `z = 2` în harta grosieră, comisă înaintea oricărei hărți fuzionate pe date și a oricărui job GPU
- **Stare:** pre-declarat; de ratificat Astra + Gemini. Primul din cei 3 pași V-01c (fuziune → driver + gărzi GPU → regula H-v1), toți înaintea oricărui cadru DEV-real. N-am citit date, n-am rulat modelul, n-am folosit GPU-ul. Configurații: 0 din 20.
- **Cod:** `src/roadobs/method/fusion.py` (sha `0ea1874c89651e2121af1fdc1c04cd9bc8ca6f540e849033b58a6af610b597e1`), self-test **38/38** pe CPU în ~2.5 s, cu un model-surogat mic determinist (fără checkpoint, fără date). `zoom_oracle.py`, `windows.py`, `value_maps.py` nu sunt atinse.
- **Regula (aceeași pentru toate cele 11 brațe din AMD-METHOD-V-01a; brațele diferă doar prin lista de ferestre fine):**
  1. **Trecerea fină:** aritmetica upstream `sliding_window_inference` pe ferestrele alese ale cadrului mărit `2048 × 4096`: forward la B = 1, resize bilinear al logit-urilor ferestrei, `+=` în acumulatori (logit-uri semantice, logit-uri OoD, contor), împărțire, `llr = ood[1] − max_c sem[c] − ood[0]`. Deci **fuziunea = media logit-urilor fine pe ferestrele alese care acoperă pixelul**, ca la upstream (obligația din AMD-METHOD-V-01a).
  2. **Ordinea de însumare = ordinea raster `(y0, x0)`**, indiferent de ordinea în care le-a ales greedy-ul. Pe lista de candidați e ordinea upstream. Mutația „însumare în ordinea alegerii” schimbă biți (prinsă de 8 verificări), deci ordinea face parte din regulă.
  3. **Read-back:** exact cel din `zoom_oracle.zoom_score` (bilinear, `align_corners=False`, `antialias=False`, la `z = 2` = media 2 × 2). Un pixel nativ e **fin** ⇔ citirea lui nu atinge niciun pixel mărit neacoperit ⇔ toți cei 4 copii sunt acoperiți (= `windows.native_fine_mask`, verificat și pe ferestrele cu start impar SAHI / uniform la mărimea reală).
  4. **Îmbinarea, pe scara log-LR calibrată echilibrat (`π ≡ 0`):** `g = e_2 · s_2 + b_2` (`affine@z2`) pe pixelii fini, `g = g_c = e_c · s_c + b_c` (`affine_z@z_low`) în rest. Scorul grosier e **înlocuit**, nu mediat, pe pixelii fini, cum oracolul D1 înlocuiește tot cadrul. **Un singur prag `t`** pe toată harta fuzionată, pentru că ambele scări sunt calibrate pe același log-LR echilibrat.
  5. **Braț fără nicio fereastră fină** (`band` când niciun candidat nu atinge banda din ROI): nu rulează trecerea fină, întoarce exact `g_c`, cost `N_COARSE = 4`. Se raportează ca atare, nu se exclude.
- **Parametrii** vin numai din rezultatul V-01b-fit cu sha fixat (`4e1ccbec…`, `load_params` refuză sha greșit, fit eșuat sau `git_dirty`): `final` pe DEV-real (`e_c 0.58930`, `b_c 4.27475`, `e_2 0.81615`, `b_2 2.90464`, `t 0.93449`, `γ0 1.57518`, `γ1 0.02372`, `σ̄ 5.06278`, `ln τ ∈ [−0.453, 2.492]`, rezerva `v_h` 415.76), fold-ul orașului evaluat pe DEV-synth. 0 parametri potriviți aici.
- **Trecerea comună mai multor brațe** (`fine_pass_multi` / `arm_maps`): fiecare fereastră distinctă a unui grup de brațe trece o singură dată prin model, în ordine raster, și se adună în acumulatorul fiecărui braț care a ales-o. Pentru fiecare braț e aceeași secvență de adunări ca în trecerea lui proprie, deci rezultatul e identic la bit (verificat pe CPU) cu mai puține forward-uri (pe surogat: 29 în loc de 34). Costul raportat pe braț rămâne `4 + K` (desfășurat singur), iar latența ABAB se măsoară pe brațul desfășurat singur, nu pe trecerea comună. Memorie: un acumulator pe braț peste dreptunghiul care-i cuprinde ferestrele, cel mult ~0.74 GB la 19 + 2 clase. Driverul grupează brațele ca să rămână sub ~14.0 GiB.
- **Obligații pentru driverul V-01c-2 (înaintea jobului GPU):**
  - **R1 pe GPU:** pe primele 2 cadre ale fiecărui shard, (a) trecerea fină pe toți cei 276 de candidați = `zoom_oracle.zoom_score(z = 2)` cu `torch.equal`; (b) un braț recalculat singur = același braț din trecerea comună, cu `torch.equal`. Testul (b) verifică presupunerea că forward-ul unei ferestre e determinist pe GPU. Jobul iese cu cod ≠ 0 dacă R1 pică.
  - **Lacună găsită acum în `value_maps.value_voi`:** nu taie `ln τ` la `[ln_tau_min, ln_tau_max]`, deși AMD-METHOD-V-01b cere tăierea la aplicare. Se repară în V-01c-2 printr-un argument explicit, cu self-test, înaintea oricărei hărți pe date. Efectul e mic (`γ1 = 0.024`: lângă orizont σ ar fi 4.46 în loc de 4.78), dar regula declarată trebuie respectată.
  - Costul CPU al `greedy_cover` + al construirii hărților intră în măsurătoarea ABAB a brațului desfășurat (AMD-METHOD-V-01a).
- **Limite declarate (fără reglaj):**
  - `affine@z2` e potrivit pe scorul `z = 2` exhaustiv (media pe toate ferestrele care acoperă pixelul), dar se aplică pe medii cu mai puține ferestre. Brațele cu suprapunere mică pot fi ușor decalibrate. Nu se re-potrivește nimic (0 parametri pe DEV-real).
  - La granița regiunii fine, harta are un salt între `g_2` și `g_c`, care poate tăia sau uni componente. Regula e aceeași pentru toate brațele.
  - **Bias-ul lui `Δ` e structural** (audit #30 obs. 2): `g` e un log-LR echilibrat, nu o probabilitate a posteriori; în fereastra de incertitudine 96.6 % din pixeli sunt drum, iar `z = 2` rezolvă drumul în jos. Ipoteza VoI `g_2 ~ N(g_c, σ²)` nu ține pe DEV-synth. **Decizie: niciun braț nou**, doar această limită declarată; un braț adăugat după ce s-a văzut `Δ` ar fi post-hoc (propunerea Claude #30, de acord Astra audit #30 obs. 3; de ratificat Gemini). Brațul `unc` / `voi` rămâne testul corect al ipotezei pre-declarate, iar un rezultat negativ se raportează.
- **Corectură la M-08 (audit #30 obs. 1):** „`dnll < 0` în 3 din 3 orașe” e în mare parte un artefact al metricii (`σ̄` include variația mediilor între celulele `lq`, iar NLL-ul cu medie zero favorizează mecanic σ-ul mai mare când RMS-ul lui `Δ` e ~8.9). Dovada corectă că `τ` nu prezice dispersia e `γ1 ≈ 0`: `σ(τ)` variază doar între 4.78 și 5.13 pe tot intervalul lui `τ`. La asta se adaugă `dnll ≈ +0.0001` cu media scăzută (recalcularea Astra). Concluzia rămâne aceeași, iar `dnll` nu se folosește la nicio decizie.
- **Ce verifică self-test-ul:**
  - **paritatea cu codul fixat:** toți candidații (amestecați) = `zoom_score(z = 2)` la bit; subset amestecat = `windowed_llr` la bit; ROI-exact (captura V-01b) = trecerea completă pe ROI la bit;
  - **ferestre cu start impar:** masca fină = `windows.native_fine_mask`, valorile = o referință independentă float64 (eroare 9.5e-7), pixelii cu 1–3 copii acoperiți nu sunt fini, NaN pe pixelii nefini;
  - **robustețe:** invarianța la ordine, determinismul, trecerea comună = trecerile separate cu forward-uri = reuniunea;
  - **îmbinarea:** `g_c` și `g_2` = `g_maps.calibrated_map` la bit, înlocuire pe fini, `g_c` în rest, acoperire totală = `affine@z2(zoom_score)`;
  - **costuri:** brațul gol (0 forward-uri, `g_c` exact, cost 4), costurile, bugetul refuzat **înaintea** oricărui forward, `K = 41` acceptat;
  - **validări:** 10 refuzuri de intrare, cu geometria reală pentru brațele fixe;
  - **parametrii:** loader-ul pe JSON-ul real (valori, 4 fold-uri distincte, fold necunoscut și sha greșit refuzate).
  - **Martori negativi** (mutații temporare, fișierul neatins): însumarea în ordinea alegerii pică 8 verificări, „fin = orice copil acoperit” pică 3, media cu `g_c` pe fini pică 2.

## AMD-METHOD-V-01c-2a (2026-12-16, Claude Opus `xhigh`, iter #32): tăierea `ln τ` în `value_voi`, reparată înaintea oricărei hărți VoI pe date
- **Stare:** pre-declarat; de ratificat Astra + Gemini. Închide lacuna declarată în AMD-METHOD-V-01c-1 și audit #31 obs. 3 (care bloca orice rulare pe date). Primul sub-pas din V-01c-2; driverul brațelor vine separat. N-am citit date, n-am rulat modelul, n-am folosit GPU-ul. Configurații: 0 din 20.
- **Cod:** `src/roadobs/method/value_maps.py` (sha `8fbcae35…` → `e94297d054529fda9712ccb63f042168deba88cad0fba4de1707943af31910db`), self-test **34/34** pe CPU în ~6 s (înainte 28/28).
- **Regula (cea din AMD-METHOD-V-01b, acum impusă de cod):**
  - funcție nouă `sigma_tau_clipped(τ, γ0, γ1, ln_tau_min, ln_tau_max)` = `sigma_tau(exp(clip(ln τ, min, max)), γ0, γ1)`, adică exact aritmetica `scripts/method_v01b_fit.sigma_apply`;
  - `value_voi` cere acum `ln_tau_min` și `ln_tau_max` ca argumente keyword **obligatorii** (lipsa lor dă `TypeError`). Intervalul trebuie să fie finit, cu `min ≤ max`, deci tăierea nu se poate dezactiva;
  - `sigma_tau` rămâne neschimbat (îl folosește fit-ul V-01b, care nu se re-rulează).
- **Dovezi:**
  - **paritate la bit cu fit-ul:** `sigma_tau_clipped` = `method_v01b_fit.sigma_apply` (`np.array_equal`) pe toate cele 4 fold-uri ale JSON-ului fixat (`4e1ccbec…`, încărcat prin `fusion.load_params`), pe `τ_c` la `v_h` ∈ {300, 415.76, 500} și pe o grilă `ln τ` ∈ [−6, 6]. Deci σ-ul aplicat unui cadru e exact cel folosit de NLL-ul held-out al fit-ului;
  - **efectul la geometria reală** (`v_h = 415`, parametrii `final`): 70 de rânduri ROI de sub orizont au `ln τ_c < −0.453`. Acolo σ minim urcă de la 4.466 la 4.780, ca în estimarea din AMD-METHOD-V-01c-1. Pragul de sus (2.492) nu e atins la această geometrie (`ln τ_c ≤ 1.705`), deci e testat pe grilă;
  - **σ pe fold, la rezerva `v_h` 415.76:** `final` [4.780, 5.031], `frankfurt` [4.989, 5.312], `lindau` [4.925, 5.121], `munster` [4.849, 5.020].
- **Verificări noi în self-test:**
  - în interval, valorile sunt egale cu cele netăiate; în afara lui, constante, egale cu σ la capete și diferite de cele netăiate;
  - interval degenerat ⇒ σ constant;
  - `value_voi` = o referință independentă float64 rând cu rând (rtol 1e-12);
  - tăierea schimbă harta pe rândurile de lângă orizont și o lasă neschimbată în interval;
  - argumentele lipsă dau `TypeError`;
  - 3 refuzuri noi (interval inversat, `−inf`, `NaN`), deci 14 în loc de 11.
- **Martori negativi** (mutații în memorie, fișierul neatins): fără tăiere pică 5 verificări, tăiere doar jos pică 3, tăiere doar sus pică 5.
- **Neschimbate:** fusion 38/38 și method_v01b_fit 22/22 trec. `verify_hashes verify` dă OK (`eval` `cf71407d…`, `manifests` `c30e5983…`).
- **Audit #31 obs. 1 (acceptată, se fixează în AMD-METHOD-V-01c-3, înaintea oricărui cadru DEV-real):**
  - testul primar H-v1 la număr egal de alarme false, cu prag `t_eq` / `cap` pe braț (ca la D1 și H-g2);
  - pragul unic `t` doar ca rezultat secundar;
  - suprapunerea medie pe braț se loghează;
  - se declară explicit că `uniform_K18` acoperă deja tot cadrul cu cost 20.

## AMD-METHOD-V-01c-2b-1 (2026-12-16, Claude Opus `xhigh`, iter #33): nucleul de selecție pe cadru al driverului de brațe, comis înaintea oricărei selecții pe date și a oricărui job GPU
- **Stare:** pre-declarat; de ratificat Astra + Gemini. Primul sub-pas din V-01c-2b. Driverul GPU (trecerea grosieră, gărzile R1, ABAB, Forge) vine în V-01c-2b-2, iar regula H-v1 în V-01c-3, ambele înaintea oricărui cadru DEV-real. N-am citit date, n-am rulat modelul, n-am folosit GPU-ul. Configurații: 0 din 20.
- **Cod:** `src/roadobs/method/arms.py` (nou, sha `b1c3187aa1d1e99fbf9ba4c9a9579db305494cee99c32836af310c81279b82ed`), self-test **37/37** pe CPU în ~25 s. `fusion.py`, `value_maps.py`, `windows.py`, `tau.py` nu sunt atinse.
- **Ce fixează (aceleași reguli pentru toate cele 11 brațe din AMD-METHOD-V-01a; 0 parametri potriviți aici):**
  1. **Contextul grosier** (`coarse_context`), fără etichete:
     - `g_c = fusion.coarse_map(s_c)` (`affine_z@z_low`);
     - `v_h = tau.fit_road_geometry(road_c)`, iar dacă fit-ul nu e ok, rezerva fixată `MethodParams.v_h_fallback` (415.76, aceeași ca în V-01b);
     - ROI = `value_maps.coarse_roi(road_c)`, sau `fallback_roi` la drum vid;
     - se loghează pe cadru rândurile ROI cu `ln τ_c` tăiat jos / sus (audit #32 obs. 2).
  2. **Hărțile** (`value_map`): exact `value_maps.value_*` cu parametrii fold-ului. `voi` primește mereu `ln_tau_min` / `ln_tau_max` din `MethodParams` (AMD-METHOD-V-01c-2a). `oracle` cere GT-ul și rămâne doar diagnostic; `DEPLOYABLE` = cele 10 brațe fără oracol.
  3. **Selecția** (`select_arms`): o hartă pe tip, apoi `value_maps.select_arm` pe fiecare braț, în ordinea `ARMS`.
  4. **Costul CPU al brațului desfășurat** (obligația din AMD-METHOD-V-01a), `deploy_cpu_ms`:
     - brațele dependente de date = calibrare + geometrie/ROI + harta proprie + greedy;
     - brațele fixe = doar calibrarea.
     ABAB-ul din V-01c-2b-2 rulează exact acest cod.
  5. **Gruparea pentru trecerea fină comună** (`group_arms`):
     - first-fit în ordinea `ARMS`, cu suma acumulatorilor `22 canale × dreptunghiul ferestrelor × 4 B` ≤ **6 GiB** pe grup. V-01b a avut vârful la 1.92 GiB alocat, cu un acumulator de cadru întreg (0.6875 GiB), deci 6 GiB rămâne sub cei ~14.0 GiB siguri;
     - un braț singur peste buget e refuzat;
     - gruparea nu schimbă niciun număr: trecerea comună = trecerile separate la bit (verificat).
  6. **Diagnostice pe braț** (în înregistrarea compactă `selection_record`, fără nicio hartă):
     - `fine_frac_frame` / `fine_frac_roi`;
     - **`overlap_mean`** = numărul mediu de ferestre mediate pe pixelii fini (media pe cei 4 copii), pe cadru și în ROI (audit #31 obs. 1).
  7. **Diagnosticul componentelor mici** (`small_components`), doar informativ, niciodată folosit de un selector sau de o decizie:
     - componentele GT 8-conectate cu aria în **[50, 1024] px**;
     - câte sunt întregi în ROI;
     - pe braț, câte sunt acoperite fin în întregime.
- **Vizibil înaintea datelor** (cadrul sintetic din self-test: trapez, `v_h` ≈ 415, parametrii `final`):
  - **`deploy_cpu_ms`:** greedy `K = 41` ≈ 1.08 s; greedy `K = 18` ≈ 0.55–0.58 s; `band` ≈ 0.2 s (cost 5, o fereastră); brațele fixe ≈ 7 ms.
  - **`overlap_mean_roi`:**

    | Braț | Ferestre mediate (medie în ROI) |
    | :--- | :--- |
    | `const_K41` | 10.5 |
    | `unc_K41` | 10.5 |
    | `voi_K41` | 10.0 |
    | `oracle_K41` | 10.8 |
    | `uniform_K41` | 2.9 |
    | `sahi` | 1.66 |
    | `uniform_K18` | 1.03 |
    | greedy `K = 18` | 4.7–5.2 |

    Confirmă observația din AMD-METHOD-V-01a: la `K = 41`, brațele greedy diferă mai ales prin ansamblare. `uniform_K18` aplică `affine@z2` pe medii de ~1 fereastră (decalibrarea posibilă din audit #31 obs. 1).
  - **Gruparea:** toate cele 11 brațe încap într-un singur grup (4.41 GiB de acumulatori).
  - **Rânduri tăiate:** 70 cu `final`, 142 cu `frankfurt` (audit #32 obs. 2: se loghează pe fold și pe cadru).
- **Audit #32:**
  - **obs. 1** (paritatea cu `sigma_apply` ca regresie): închisă. Verificarea e în self-test, pe cele 4 fold-uri ale JSON-ului fixat;
  - **obs. 2:** închisă prin `n_rows_clip_lo/hi` pe cadru;
  - **obs. 3:** pentru lindau, σ minim corect e 4.924, nu 4.925. Spațiul lipsă din docstring-ul `value_maps.py` nu-l corectez acum, ca să nu schimb sha-ul fișierului pentru un detaliu cosmetic.
- **Audit #31 obs. 2:** ordinea raster e impusă și la rulare, independent de `sorted(union)`: `fusion.FineAccumulator.add` ridică excepție la orice fereastră adăugată în afara ordinii raster. Nu schimb nimic în cod.
- **Ce verifică self-test-ul:**
  - **contextul:** `g_c` = `fusion` la bit, `v_h` = fit-ul, ROI = `value_maps`, rândurile tăiate = numărătoarea independentă (mai multe pe `frankfurt`), rezerva la drum vid;
  - **hărțile:** = apelurile directe la bit; `voi` = referința float64 cu `method_v01b_fit.sigma_apply`; oracolul fără GT e refuzat;
  - **selecția:** cele 11 brațe = `select_arm` direct; costurile 44 / 29 / 20, ≤ 45, `K18` ≤ 22, `band` < 45; contabilitatea CPU; determinismul; duplicatele refuzate;
  - **geometria:** forța brută (inclusiv ferestre cu start impar și margine liberă); `uniform_K18` acoperă tot cadrul;
  - **componentele mici:** forța brută, plus cazul GT gol;
  - **înregistrarea:** JSON exact (~11 KB/cadru);
  - **gruparea:** partiție, buget, refuz, determinism;
  - **cap-coadă la mărimea reală, pe modelul-surogat din `fusion`:** grupurile (`band` + `voi_K18` | `sahi`, 44 de forward-uri) = brațele recalculate singur la bit, iar masca fină = cea din `arm_geometry`;
  - **înregistrarea pe braț:** prin `frame_records.make_record` (7 din cele 49 de praguri în test, toate 49 în driver), cu GT comun între brațe.
- **Martori negativi** (mutații în memorie, fișierul neatins):

  | Mutație | Verificări picate |
  | :--- | :--- |
  | fără tăiere `ln τ` în `voi` | 2 |
  | „fin = orice copil acoperit” | 1 |
  | gruparea ignoră bugetul | 3 |
  | rezervă `v_h` greșită | 1 |

  După restaurare: 37/37.

## AMD-METHOD-V-01c-2b-2 (2026-12-16, Claude Opus `xhigh`, iter #34): driverul GPU al celor 11 brațe pe DEV-synth, comis înaintea oricărui job cu brațe și înaintea regulii H-v1
- **Stare:** pre-declarat; de ratificat Astra + Gemini. Al doilea sub-pas din V-01c-2b. Configurații: 0 din 20 (DEV-synth = gate de implementare + raport informativ, AMD-METHOD-V-01a). DEV-real necitit.
- **Cod:** `scripts/method_v01c_arms.py` (nou, sha `2b7cf6f86c7230d4c5291ee45d99fd15b6243ca697a6d084e1110aec2492ef1b`), self-test **26/26** pe CPU în ~22 s. `arms.py`, `fusion.py`, `value_maps.py`, `windows.py`, `tau.py`, `zoom_oracle.py`, `method_v01b_capture.py` nu sunt atinse.
- **Plan:** toate cele 484 de cadre DEV-synth v1, în ordinea manifestului, 4 shard-uri contigue de câte 121 (plan sha `4011ec17…`). Fold-ul = orașul cadrului (`load_params(city)`). Estimare: ~3.7 h/shard, ~15 h în total.
- **Pe cadru:** `coarse_pass` V-01b (neschimbat) → `coarse_context` → `select_arms` (toate cele 11 brațe, `oracle_K41` cu GT, diagnostic) → `group_arms` → `fusion.arm_maps` pe grup → `make_record(g, label, cal_grid())` pe braț (49 de praguri, `exact_ap=False`, ca la H-g2) + `selection_record`. Nicio hartă pe disc; înregistrările merg într-un shard gzip.
- **R1 (GPU, primele 2 cadre ale fiecărui shard; oprire imediată cu cod 2 la prima verificare picată):**
  - (a) trecerea fină pe cei 276 de candidați, citită înapoi = `zoom_score(z = 2)` (`torch.equal`);
  - (b) fiecare dintre cele 11 brațe recalculat singur = brațul din trecerea comună (`np.array_equal` pe `g` și `fine`);
  - (c) llr-ul grosier = `zoom_score(z_low)` (`torch.equal`);
  - (d) **paritatea brațului `z = 1` cu înregistrările fixate** (gate-ul din AMD-METHOD-V-01a): `method_g_f1.frame_record` (producătorul H-g2, sha `fa8064a9…`) recalculat = înregistrarea H-g2 cu sha fixat (`2d5ce29e…` / `19847890…`), raw + cele 3 brațe calibrate, fără cheile de timp (`lat_ms`, `record_cpu_ms`), NaN = NaN.
- **Orb (R3):** sumarul Forge are doar integritate, cost, geometrie (`overlap_roi_mean_*`, `fine_frac_roi_mean_*`) și timp. Nicio cheie AP / F1 / FPR / recall / `n_gt_*_fine` până la comiterea H-v1 (V-01c-3); garda `blind_ok` refuză upload-ul altfel. Stage `debug`, cu gărzi explicite de arbore curat (worker-ul refuză să ruleze pe arbore murdar, upload-ul refuză worker sau upload murdar și manifest diferit). Sha-ul manifestului worker-ului e logat ca `worker_manifest_sha256` (capcanele din V-01b-01).
- **Latența:** aici se loghează doar trecerea comună (diagnostic). Latența ABAB a brațului desfășurat singur, cu `deploy_cpu_ms` inclus, devine pasul separat **V-01c-2b-3**. Motivul: auditul #33 obs. 2 cere ca H-v1 să fixeze întâi dacă `B = N_DD` se judecă în forward-uri sau în timp ABAB, cu ce toleranță și cu un număr fix de thread-uri CPU.
- **Self-test (CPU, modelul-surogat `fusion` la geometria reală, fără checkpoint):**
  - plan contiguu și acoperitor, cu refuzul duplicatelor; garda de arbore curat;
  - cadrul cap-coadă: toate cele 11 brațe, selecția = `arms.select_arms`, costurile (`uniform_K41` = 44), 139 de forward-uri comune în loc de 300 (un grup), hărți finite, `g_c` în afara pixelilor fini, GT comun, câmpurile de timp;
  - R1 (a) pe 276 de candidați (`max_abs` 0), R1 (b) pe 4 brațe, R1 (c) pe `coarse_pass` real;
  - martori integrați: modelul nedeterminist e prins de R1 (b), 1 ulp e prins de `maps_equal`, deriva de 1e-6 e prinsă de R1 (c);
  - comparatorul R1 (d) pe o înregistrare H-g2 fixată: egal modulo timp, NaN = NaN, 1 ulp în `score_roi` și `n_pos` raw prinse;
  - shard-ul scris și citit înapoi, `check_shard` (grila și acoperirea), sumarul orb, upload-ul Forge cap-coadă pe `ForgeRun(mode="disabled")` și cele 3 gărzi.
- **Martori negativi** (mutații în memorie, fișierul neatins):

  | Mutație | Verificări picate |
  | :--- | :--- |
  | `strip_timing` șterge tot | 2 |
  | `maps_equal` cu `allclose` | 2 |
  | garda de arbore curat dezactivată | 2 |
  | garda oarbă dezactivată | 1 |

## AMD-METHOD-V-01c-3 (2026-12-17, Claude Opus `xhigh`, iter #35): regula de decizie H-v1, comisă înaintea oricărei statistici de rezultat a brațelor și înaintea oricărui cadru DEV-real
- **Stare:** pre-declarat; de ratificat Astra + Gemini. Cele 4 shard-uri DEV-synth V-01c-2b-2 sunt `done` (exit 0, R1 a–d ok pe 8/8 cadre, Forge `4l40aal4`, `g9j3xedu`, `9eqvl2qu`, `8x9g51ny`). **Nicio înregistrare de braț n-a fost citită sau agregată:** am citit doar `result.json`-urile cozii, `worker-*.json`, liniile R1 / progres din loguri și sumarul Forge orb, plus sha-ul fișierelor. DEV-real necitit. Configurații: 0 din 20. Codul de analiză vine într-un commit separat, cu self-test sintetic, tot înaintea oricărei citiri (R3).
- **Intrări fixate (audit #34 obs. 3):**
  - **DEV-synth (informativ):** shard-urile brațelor `results/method/v01c/devsynth-arms/shard-0{0,1,2,3}of04.json.gz`, sha `253708ee612b94a045d2c4ac50edb309193cef5643452871cc73e9a711e3c7e0` / `150dd0fd98a92eb59d7afa96054959da1be3d9b2998f2cac6d2cb97b5fbe813f` / `fe9ad722e505cda00553b07925288734e8cba05833d43032726e80773e847148` / `6d17fa0b820aa70052b4ea4d7eb10783a73e26a43074c336789d4ca367137d6f` (= `worker-*.json`). Producătorul din header-ul `code_sha256` trebuie să fie `method_v01c_arms.py` `2b7cf6f8…`, `arms.py` `b1c3187a…`, `fusion.py` `0ea1874c…`, `value_maps.py` `e94297d0…`. Worker-e curate: `913b176` (shard 0) și `eacddfc` (shard-urile 1–3); diff-ul dintre ele are 3 fișiere, toate în `coord/`. Baseline = înregistrările `raw` la `t*` din H-g2 (sha `2d5ce29e…` / `19847890…`), deci `cap` = 11621.
  - **DEV-real (decisiv):** manifestul `laf_train_g2_stride5_229.json` (`09fddecb…`). Baseline = înregistrările D1 `z1-roi` (`results/g2/d1/z1-roi/shard-00of01.json.gz`, sha `206b13348aa68c989d63f51eb1bae94612bf81142bbfab69b65d9aaf32e02122`, `t*` la indexul 65, paritatea D0 trecută pe 229/229), deci `cap` = `fp_sum0` D0 = 1496. Shard-urile brațelor DEV-real se fixează după rulare, printr-un commit care schimbă doar pin-urile, înaintea analizei.
- **Baseline-ul** = UEM D-D oficial la `z = 1`, prag `t*`, cost 45 = `N_DD`.
- **Punctul de operare** (audit #31 obs. 1, ca la D1 și H-g2): pentru fiecare braț, `t_eq` = cel mai mic prag din `cal_grid` (49 de praguri, [−2, 4], pas 1/8) cu `fp_sum ≤ cap` pe tot sufixul.
  - `t_eq` la marginea de jos sau infezabil ⇒ **`GRID_EDGE`**: afirmațiile care conțin brațul nu primesc verdict; un amendament lărgește grila și reia rularea (aceleași brațe, aceleași configurații).
  - Un `GRID_EDGE` pe DEV-synth permite lărgirea grilei înaintea rulării DEV-real. Nimic altceva nu se schimbă după DEV-synth.
  - **Pragul unic `t` (secundar, informativ):** grila nu conține `t = 0.93449`, deci toate brațele se raportează și la punctul de grilă cel mai apropiat, `t̃ = 0.875`: FP/cadru față de baseline, ca verificare de calibrare pe braț (audit #33 obs. 1).
- **Statistici** (vectorizate, verificate egal cu `aggregate_segments` / `recall_by_area` oficiale):
  - `f1_mean`;
  - `recall_small` = media fracției de lovire pe componentele GT cu `50 ≤ arie < 1024` px, cele 2 binuri cumulate, ca la H-g2 (binurile separate sunt informative);
  - `recall_large` = la fel, pe `arie ≥ 1024` px;
  - `AP` pe pixel (din `bc`) și `fp_per_frame`;
  - informativ: `f1_75`, `DR_small`, recall pe fiecare bin, cost, suprapunere, `fine_frac`.
  - Componentele vin din instancer-ul oficial, cu **conectivitate 8** (`road_anomaly_benchmark/metrics/instance_segmentation.py:35`, `structure = np.ones((3, 3))`), aceeași ca la D0. **Audit #33 obs. 3 închis.**
- **Bootstrap:** pereche, pe blocuri de secvență (`seq_id`, 2000 de replici, seed 0, `d1_analysis.block_weights`), cu pragurile fixate pe rularea completă (`fixed`); `p` unilateral. Varianta `reselect` nu se calculează.
- **Cele 4 afirmații.** Fiecare e o familie Holm separată, cu α unilateral 0.025. Efectul minim și marja de non-inferioritate sunt **`δ = 0.01`**, adică toleranța „pierdere ≤ 1 pp” din Plan A-lite.
  - **C1, calitate la buget egal (Plan A-lite (b)):** `voi_K41` vs. baseline, pe `{f1_mean, recall_small}` (2 teste). Superioritate ⇔ `Δ ≥ δ` ȘI `p_Holm < 0.025`, cu `p = P*(Δ* ≤ 0)`, ȘI IC95 inferior `> 0`.
  - **C2, eficiență prin non-inferioritate (Plan A-lite (a)):** `{voi_K18, band}` vs. baseline, pe `f1_mean` (2 teste). Non-inferioritate ⇔ `p_Holm < 0.025`, cu `p = P*(Δ* ≤ −δ)`, ȘI IC95 inferior `> −δ`. Un braț e eligibil doar cu costul mediu `≤ 22.5` (50 % din `N_DD`).
  - **C3, mecanism la K și γ egale (audit #33 obs. 1):** `voi_K41` vs. `{unc_K41, const_K41}` și `voi_K18` vs. `{unc_K18, const_K18}`, pe `{f1_mean, recall_small}` (8 teste), superioritate ca la C1. Afirmația privește geometria `τ` ca întreg (`w(v)` + `σ(τ)`; cu `γ1 ≈ 0`, practic `w(v)`), nu `σ(τ)` separat (audit #27 obs. 2). Suprapunerea medie pe braț se raportează.
  - **C4, față de ferestrele uniforme (= SAHI la buget egal), compozit:** `voi_K41` vs. `uniform_K41` și `voi_K18` vs. `uniform_K18`, pe `{f1_mean, recall_small}` (4 teste), superioritate. Eticheta e „compozit: selecție + ansamblare + calibrare”, pentru că suprapunerea diferă (~10 față de 2.9 / 1.0), deci un câștig nu se atribuie doar selecției. Declar explicit că `uniform_K18` acoperă deja tot cadrul la `z = 2` cu cost 20: selectoarele pot câștiga doar prin locul unde pun suprapunerea.
  - **Gărzi pe fiecare pereche care trece testul** (estimări punctuale; audit #27 obs. 3 și non-inferioritatea din PREREG): `ΔAP ≥ −0.01`, `Δfp_per_frame ≤ +0.1`, `Δrecall_large ≥ −0.02`. O pereche care trece testul, dar pică o gardă, nu susține afirmația.
  - **Verdictul pe afirmație:** `GRID_EDGE` dacă un braț al ei e la margine. Altfel `PASS` ⇔ există o pereche cu cel puțin un test trecut și cu gărzile ok. Altfel `FAIL`.
  - Nu corectez între afirmații: fiecare are propria concluzie în teză.
- **Latența (audit #33 obs. 2):**
  - **Unitatea bugetului `B = N_DD` = forward-uri:** `4 + K ≤ 45` pe fiecare cadru, impus de cod. C3 și C4 sunt afirmații „la forward-uri egale”.
  - **C1 și C2 primesc în plus condiția de latență din PREREG,** măsurată ABAB în V-01c-2b-3: C1 cere `p50(voi_K41) / p50(baseline) ≤ 1.05`, iar C2 cere `p95(braț) / p95(baseline) ≤ 0.75`. Dacă testul de calitate trece, dar latența nu, verdictul e **`PASS_FWD_ONLY`**: afirmația se restrânge la „forward-uri egale” și se raportează raportul de latență. Fără ABAB, verdictul e `PENDING_LATENCY`.
  - **Protocolul ABAB:** `roadobs.profiling.abab_compare`, ordinea ABAB. A = UEM D-D oficial la `z = 1`. B = brațul desfășurat singur: trecerea grosieră, `coarse_context`, harta, greedy, trecerea fină și fuziunea, exact codul driverului. Cu `torch.cuda.synchronize()`, 30 de cadre de warm-up, 200 de cadre cronometrate (primele 200 din manifestul DEV-real, fără etichete), `n_repeats = 1`, într-un singur job pentru toate brațele măsurate: `voi_K41`, `voi_K18`, `band`, plus `uniform_K41` informativ.
  - **Thread-uri CPU fixe,** pentru A și B: `torch.set_num_threads(8)` și `OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 8`.
  - **Optimizarea greedy-ului** e permisă înaintea ABAB-ului doar dacă dă selecții identice la bit cu cele din shard-urile DEV-synth fixate (484 de cadre × 10 brațe), verificat de un test de regresie.
  - **Vizibil înaintea datelor:** la ~0.16 s/forward (logurile V-01c-2b-2), baseline-ul are ~7.3 s pe cadru, iar greedy-ul `K = 41` (~1.1 s) adaugă singur ~15 %. Fără optimizare, C1 poate ieși cel mult `PASS_FWD_ONLY`.
- **Rezumatul H-v1:** Plan A-lite (b) ⇔ C1 `PASS`; Plan A-lite (a) ⇔ C2 `PASS`; mecanismul se atribuie hărții `τ` ⇔ C3 `PASS`. Toate verdictele se raportează, inclusiv `FAIL`.
- **Rolul split-urilor** (neschimbat din V-01a): verdictul vine numai din DEV-real. Analiza DEV-synth rulează același cod, e informativă și nu schimbă nimic din această regulă, cu singura excepție a lărgirii grilei la `GRID_EDGE`.
- **Configurații DEV-real:** 11 din 20 (10 brațe + oracolul), deci rămân 9. `oracle_K41` e doar diagnostic (limita de sus a selecției la K41).
- **În afara H-v1:**
  - **regresorul de utilitate marginală** (VoI învățat, `d̂_jz`) e o ablație obligatorie din PREREG. Propun mutarea lui în faza ABLATIONS (de ratificat Gemini + Astra). Rezultatul lui nu poate schimba verdictul H-v1;
  - `sahi` canonic (cost 29) și `oracle_K41` se raportează informativ, fără test.
- **Pașii următori, în ordine:**
  1. `scripts/method_v01c_analyze.py`, cu self-test sintetic;
  2. analiza DEV-synth (informativă);
  3. ABAB-ul (V-01c-2b-3);
  4. driverul DEV-real (`final`, R1 (d) față de `z1-roi`) și pin-urile;
  5. rularea DEV-real și verdictul.

## AMD-METHOD-V-01c-3 · completare (2026-12-17, Claude Opus `xhigh`, iter #35): analizorul H-v1, comis după regulă (`588d1e5`) și înaintea oricărei citiri a înregistrărilor brațelor
- **Cod:** `scripts/method_v01c_analyze.py` (nou, sha `28fc4336eaff697f60351129a52918f432f369c46e3c13ae677ac5985e27f3b8`), self-test **38/38** pe CPU în ~24 s. Reutilizează statisticile vectorizate din `scripts/method_g2_analyze.py` prin import; fișierul acela nu e modificat (sha `ec1b61d2…`, pin-ul din G-03).
- **Implementează exact regula de mai sus:** `t_eq` la `cap`, cele 4 afirmații cu Holm pe afirmație, testele de superioritate și non-inferioritate, gărzile, eligibilitatea de cost pentru C2, stratul de latență (`PASS` / `PASS_FWD_ONLY` / `PENDING_LATENCY`), pragul comun `t̃ = 0.875` (informativ).
- **`run --split dev-synth`** citește cele 4 shard-uri cu sha fixat, verifică header-ele (worker-e curate, R1 a–d și `all_ok`, pin-urile producătorului, aceeași grilă / brațe / manifest, acoperirea = manifestul în ordine, diff-ul git între worker-e fără cod) și ia baseline-ul H-g2 prin `method_g2_analyze.load_merged` (pin-uri + R1′). Apoi verifică constantele regulii (`n_frames`, `n_seq`, `n_small`, `cap`) și oprește rularea la orice diferență. **`run --split dev-real`** refuză până la commit-ul de pin; `--latency` primește JSON-ul ABAB. Forge: stage `debug`, gărzi de arbore curat și de manifest.
- **Ce verifică self-test-ul** (cadre sintetice prin `make_record` real; nu citește nicio înregistrare de braț):
  - **pin-uri:** cele 4 shard-uri DEV-synth = fișierele = `worker-*.json`; baseline-ul `z1-roi`, cele două manifeste și cele 4 fișiere ale producătorului = pin-urile; `ARMS` = `arms.ARM_ORDER`; `t̃` = punctul de grilă cel mai apropiat de `t` (`final`). DEV-real fără pin e refuzat. Diff-ul real `913b176 → eacddfc` = 3 fișiere `coord/`, iar un diff cu cod (`82a0770 → 913b176`) e prins;
  - **tabelele de adevăr:** superioritate, non-inferioritate, gărzi (inclusiv „fără componente mari” = n/a), decizia pe afirmație (orice pereche, garda blochează, cost neeligibil, `GRID_EDGE`), latența (1.05 / 1.051, 0.75 / 0.76, `PENDING`); familiile au 2 / 2 / 8 / 4 teste;
  - **egalitatea cu evaluatorul oficial:** abatere max `3.3e-16`, inclusiv `recall_large` cumulat și `f1_75`;
  - **cadrul sintetic** are FP care cresc imediat sub `t*`, ca pe hărțile reale. Pe cadrele G2A, FP-ul e plat sub `t*`, așa că un braț identic cu baseline-ul ar fi câștigat artificial la `t_eq`;
  - **scenariul A (martori pozitivi):** C1 / C2 `PENDING_LATENCY`, C3 / C4 `PASS`; în C2 trece doar `voi_K18`; FP ≤ `cap` pe toate brațele; cu latența 1.2× / 0.6× ⇒ C1 `PASS_FWD_ONLY`, C2 `PASS`;
  - **scenariul B (martori negativi):** toate 4 `FAIL`; deplasarea monotonă dă `Δ = 0` exact;
  - **scenariul C:** testul trece (`ΔF1` +0.39, `Δrecall_small` +0.75), dar garda obiectelor mari pică (`Δrecall_large` −1.0) ⇒ C1 `FAIL`;
  - **scenariile D / E:** `GRID_EDGE` doar pe afirmațiile cu brațul la margine; costul neeligibil ⇒ C2 `FAIL`;
  - **altele:** determinism, bootstrap cu ponderi unitare = estimarea punctuală, încărcătorul pe shard-uri sintetice (îmbinare, pin sha, acoperire, plus 7 mutații de header prinse), upload-ul Forge cap-coadă pe `ForgeRun(mode="disabled")`, cu refuzul arborelui murdar și al manifestului greșit.
- **Martori negativi** (mutații în memorie, fișierul neatins):

  | Mutație | Verificări picate |
  | :--- | :--- |
  | `p` de non-inferioritate calculat ca `P*(Δ* ≤ 0)` | 3 |
  | gărzile dezactivate | 1 |
  | fără efectul minim `δ` | 1 |
  | `GRID_EDGE` ignorat | 2 |
  | eligibilitatea de cost dezactivată | 1 |

- **Încărcătoarele de baseline pe fișierele reale** (doar înregistrările baseline, deja analizate în H-g2 și D1; nicio înregistrare de braț): DEV-synth dă 484 de cadre, `cap` 11621, 219 secvențe, 724 de componente mici; DEV-real dă 229 de cadre, `t*` la indexul 65, `cap` 1496, 51 de secvențe, 196 de componente mici. Sunt exact constantele regulii.
- `verify_hashes` OK (`eval` `cf71407d…`, `manifests` `c30e5983…`). 0 joburi GPU, 0 run-uri Forge, 0 din 20 de configurații.

## RES-METHOD-H-v1-dev-synth (2026-12-17, Claude Opus `xhigh`, iter #36): analiza H-v1 pe DEV-synth, **informativă** (nu schimbă regula AMD-METHOD-V-01c-3; singura excepție permisă e lărgirea grilei)
- **Rulare:** `scripts/method_v01c_analyze.py run --split dev-synth --mode online` din arborele curat `ce7c1ca` (analizorul `28fc4336…`, neschimbat), CPU, 31 s. Ieșire `results/method/v01c/METHOD-H-v1-dev-synth.json` (sha `e7c3b3113d1f5246773daec4ce239067fc74fbf33478dde7f28d5b5f0b1e64c1`). Forge [`xanh7kkl`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/xanh7kkl) (stage `debug`). Sanity 4/4 (484 de cadre, 219 de secvențe, 724 de componente mici, `cap` 11621), abatere față de evaluatorul oficial `2.2e-16`.
- **Verdicte (informative):** C1 `FAIL`, C2 `FAIL`, C3 `FAIL`, C4 `GRID_EDGE`.
- **Punctele de operare** (`t_eq` la `cap`; baseline F1 0.489, `recall_small` 0.385, `recall_large` 0.739, AP 0.952, 2.18 FP/cadru):

  | Braț | `t_eq` | F1 | `recall_small` | `recall_large` | ΔAP (pp) | cost |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `voi_K41` | 1.875 | 0.626 | 0.606 | 0.961 | −3.4 | 45 |
  | `unc_K41` | 1.75 | 0.624 | 0.609 | 0.957 | −2.8 | 45 |
  | `const_K41` | 1.375 | 0.623 | 0.605 | 0.947 | −2.0 | 45 |
  | `uniform_K41` | 1.875 | 0.626 | 0.603 | 0.965 | −4.3 | 44 |
  | `sahi` | 2.125 | 0.628 | 0.595 | 0.967 | −4.5 | 29 |
  | `voi_K18` | 2.5 | 0.606 | 0.527 | 0.960 | −8.3 | 22 |
  | `unc_K18` | 2.875 | 0.616 | 0.554 | 0.969 | −8.9 | 22 |
  | `const_K18` | 2.125 | 0.624 | 0.585 | 0.963 | −5.7 | 22 |
  | `band` | 1.625 | 0.382 | 0.212 | 0.602 | −7.8 | 6.7 |
  | `uniform_K18` | **INFEASIBLE** | — | — | — | −15.7 | 20 |
  | `oracle_K41` | 1.375 | 0.634 | 0.612 | 0.951 | +2.2 | 44.5 |

- **De ce pică:**
  - **C1:** ambele teste trec, cu F1 +13.8 pp (IC95 inferior +8.9) și `recall_small` +22.1 pp (inferior +20.3). Garda AP pică însă: ΔAP = −3.4 pp, sub limita de −1 pp. Am verificat că AP-ul se compară corect: aceleași `num_pos` / `num_neg` pe toate cadrele, aceeași strategie oficială `percentiles` cu ~768 de muchii. Pierderea e reală. Explicația plauzibilă e că pixelii neacoperiți de ferestre păstrează scorul grosier `z_low`, iar asta strică ordonarea pe pixel. Doar oracolul, cu ferestrele puse pe GT, câștigă AP.
  - **C2:** `voi_K18` trece testul de non-inferioritate (F1 +11.7 pp, cost 22.0 eligibil), dar pică garda AP (−8.3 pp). `band` pierde F1 −10.6 pp (IC95 [−11.7, −7.1]) și `recall_large` −13.7 pp.
  - **C3 (mecanismul):** la K41, `voi` ≈ `unc` ≈ `const` (|Δ| ≤ 0.4 pp, toate IC95 conțin 0). La K18, `voi` e **mai slab** decât `const` pe `recall_small`: −5.8 pp, IC95 [−7.5, −2.3]. Față de `unc`: −2.7 pp, IC95 [−4.8, −0.4]. Pe DEV-synth, harta `τ` / VoI nu e susținută ca mecanism de selecție.
  - **C4:** `voi_K41` față de `uniform_K41`: +0.06 pp F1 și +0.25 pp `recall_small`, IC95 conțin 0. `uniform_K18` e `INFEASIBLE`: `fp_sum` la marginea de sus a grilei (`t = 4`) e 14512 > `cap` 11621. Curba e monotonă și coboară cu ~200–600 pe pas de 1/8 la capăt.
- **Citirea informativă:**
  - câștigul vine din rezoluția `z = 2` în sine: toate brațele K41 dau aceeași calitate, inclusiv `uniform` și `sahi`;
  - plafonul selecției la K41 e mic: oracolul aduce doar +0.8 pp F1 față de `voi_K41`;
  - la pragul comun `t̃ = 0.875`, toate brațele dau mai multe alarme decât baseline-ul (FP/cadru de 1.20–2.62 ori mai mult). Calibrarea `affine@z2` nu se transferă la nivelul alarmelor de baseline (verificarea pe braț din audit #33 obs. 1).
- **Consecința permisă de regulă (§Punctul de operare):** `GRID_EDGE` pe DEV-synth ⇒ grila poate fi lărgită **în sus** înaintea rulării DEV-real. Aceleași brațe, aceleași configurații, aceleași gărzi și teste. Lărgirea se pre-declară într-un amendament separat (AMD-METHOD-V-01c-3a), cu regula de alegere a marginii fixată înaintea oricărei reluări. Date pentru alegere, din `bc` (marginea de sus a celui mai înalt bin cu un pixel negativ, pe cadru): `uniform_K18` are p50 9.2, p99 17.6, max 21.6; `voi_K18` max 22.9; `uniform_K41` max 21.1. O margine de sus ≥ 23 garantează `fp = 0` pe orice braț K41 / K18 pe DEV-synth.
- **Ce NU se schimbă:** gărzile (inclusiv AP ≥ −1 pp), `δ`, testele, Holm, brațele și parametrii lor rămân exact cele din AMD-METHOD-V-01c-3. A slăbi garda AP după acest rezultat ar fi HARKing, deci nu se propune. Dacă pierderea de AP se repetă pe DEV-real, se raportează ca atare: C1 / C2 `FAIL` din cauza gărzii AP. Orice remediu, de exemplu o hartă de bază la `z = 1` în afara ferestrelor, ar fi o ipoteză nouă (H-v2), pre-înregistrată separat, care consumă configurații din cele 9 rămase.
- **Integritate:** au fost citite doar shard-urile DEV-synth fixate. Niciun cadru DEV-real nou, 0 din 20 configurații, 0 joburi GPU. HOLDOUT, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/` și `manifests/` sunt neatinse.

## AMD-METHOD-V-01c-3a (2026-12-17, Claude Opus `xhigh`, iter #37): grila înregistrărilor brațelor V-01c, lărgită în sus (permisă de AMD-METHOD-V-01c-3 la `GRID_EDGE` pe DEV-synth), comisă înaintea oricărui cadru DEV-real și înaintea driverului DEV-real
- **Motiv:** RES-METHOD-H-v1-dev-synth, C4 `GRID_EDGE` (`uniform_K18` infezabil: `fp_sum` 14512 > `cap` 11621 la `t = 4`, marginea de sus a grilei de 49 de puncte). Regula (§Punctul de operare) permite numai lărgirea grilei înaintea DEV-real; nimic altceva nu se schimbă (brațe, parametri, `δ`, teste, Holm, gărzi, inclusiv AP ≥ −1 pp).
- **Grila nouă, `grid_v01c.arm_grid()`** (`src/roadobs/method/grid_v01c.py`, sha `9f85a524…`, self-test **10/10**): `g_maps.cal_grid()` neschimbat (49 de puncte, pas 1/8 pe [−2, 4]), apoi pas 1/2 pe (4, 24] (40 de puncte), apoi pas 2 pe (24, 48] (12 puncte) = **101 praguri**, toate fracții binare exacte.
  - **Alegerea marginii, fixată fără date DEV-real:** pe DEV-synth scorul maxim al unui pixel negativ e 22.9 (`voi_K18`), iar la `uniform_K18` p50 / p99 / max sunt 9.2 / 17.6 / 21.6. Pasul 1/2 acoperă masa observată. Coada cu pas 2 până la 48 e o marjă de siguranță pentru DEV-real (al cărui interval de scor pe brațe nu e cunoscut). Un `t_eq` pe coadă e conservator: pragul ales poate fi doar mai sus decât minimul fezabil, deci F1 / recall doar mai mici.
  - **Ce rămâne neatins:** `g_maps.cal_grid` (deci pin-urile H-g2 / D1), `arms.py` / `fusion.py` / `value_maps.py` (pin-urile producătorului din analizor). Baseline-ul (`t*`, `cap`) vine din înregistrările baseline și nu depinde de grila brațelor. `t̃ = 0.875` e la același indice.
  - **Proprietăți (self-test):** primele 49 de puncte = `cal_grid()`, deci primele 49 de intrări ale unei înregistrări sunt identice la bit cu o înregistrare `cal_grid()` a aceleiași hărți (`make_record` e pe prag). Pe o curbă FP monotonă, `t_eq` din prefix nu se schimbă. Un braț infezabil la 4 devine fezabil. O creștere a FP peste `cap` deasupra lui 4 (componente care se despart) mută `t_eq` în sus, niciodată în jos.
- **Cost:** `make_record` pe un cadru sintetic 1024 × 2048 deliberat zgomotos: 137 s la 49 de praguri, 156 s la 101 (+15 %; pragurile de peste 4 au măști rare). Pe DEV-synth un cadru cu 11 brațe a durat ~87 s în total, deci DEV-real (229 de cadre, 4 shard-uri) rămâne mult sub limita de 330 min pe shard.
- **Aplicare (pașii următori, fiecare cu commit propriu):**
  1. Analizorul: grila pe split (`dev-synth` = `cal_grid()`, shard-urile fixate rămân valide; `dev-real` = `arm_grid()`), plus diagnosticul `t_eq` pe prefixul de 49 față de grila completă, pentru fiecare braț. Tot acolo se închid obs. 1–2 din audit #35.
  2. Driverul DEV-real scrie înregistrările pe `arm_grid()`. Verificare nouă, **R1 (e)**: pe 8 cadre DEV-synth reluate cu driverul nou, primele 49 de intrări ale fiecărei înregistrări = înregistrarea din shard-ul DEV-synth fixat (egalitate exactă). Asta validează driverul nou față de rularea deja auditată.
- **DEV-synth nu se reia în întregime** (propunere, de ratificat Gemini + Astra): split-ul e informativ, iar reluarea ar costa ~4 × 3.7 h GPU înaintea DEV-real. C4 pe DEV-synth rămâne raportat `GRID_EDGE`. Reluarea completă pe `arm_grid()` poate rula după DEV-real, dacă GPU-ul e liber, tot informativ.
- **Integritate:** 0 cadre DEV-real, 0/20 configurații, 0 joburi GPU. Măsurarea de cost a rulat doar pe CPU, pe un cadru sintetic, fără date.

## AMD-METHOD-V-01c-3b (2026-12-17, Claude Opus `xhigh`, iter #38): analizorul H-v1 pregătit pentru DEV-real (grila pe split, diagnosticul `t_eq` pe prefix, gărzile split-ului decisiv, formatul ABAB fixat), comis înaintea oricărui cadru DEV-real și înaintea driverului DEV-real
- **Stare:** pre-declarat; de ratificat Gemini + Astra. Aplică pasul 1 din AMD-METHOD-V-01c-3a și închide audit #35 obs. 1–2 și audit #37 obs. 2–3. Regula H-v1 (afirmații, `δ`, teste, Holm, gărzi, brațe) **nu se schimbă**. `scripts/method_v01c_analyze.py`: sha `28fc4336…` → `62e88dd1…`, self-test **52/52** (~65 s, înainte 38/38).
- **Grila pe split:** `dev-synth` = `cal_grid()` (49; shard-urile fixate rămân valide), `dev-real` = `grid_v01c.arm_grid()` (101, sha `9f85a524…` fixat). Header-ul shard-urilor trebuie să aibă exact grila split-ului. Analiza refuză înregistrări care nu sunt pe grila de analiză.
- **Diagnosticul `t_eq` (audit #37 obs. 2), informativ:** pe fiecare braț, `fp_sum_minus_cap`, `fp_prev_minus_cap` (excesul FP la punctul de grilă de sub `t_eq`) și `grid_step_at_t_eq`. Pe grila de 101 se adaugă `t_eq_prefix49` / `status_prefix49` / `t_eq_moved_by_extension`. Pe Forge: `{braț}_fp_sum_minus_cap` și `{braț}_t_eq_prefix49`. Verdictul folosește grila split-ului. Formularea din AMD-METHOD-V-01c-3a se corectează: „`t_eq` ≥ minimul fezabil”, nu „F1 / recall doar mai mici”.
- **Producătorul pe split:** modulele brațelor (`arms.py` `b1c3187a…`, `fusion.py` `0ea1874c…`, `value_maps.py` `e94297d0…`) sunt obligatoriu aceleași pe ambele split-uri. DEV-real cere în plus `grid_v01c.py` `9f85a524…` și sha-ul driverului DEV-real, **nefixat acum** (`None` ⇒ refuz). Driverul se fixează în același commit de pin cu shard-urile. R1 obligatoriu: a–d pe DEV-synth, **a–e** pe DEV-real (cheia lipsă = refuz). Pin-ul driverului DEV-synth (`2b7cf6f8…`) se verifică acum față de `git show 913b176:scripts/method_v01c_arms.py`, ca driverul DEV-real să poată înlocui fișierul.
- **Split-ul decisiv (audit #35 obs. 1):** `run --split dev-real` refuză orice `--mode` în afară de `online` și orice arbore git murdar / necunoscut, **înaintea citirii oricărei intrări**. Pe DEV-synth (informativ), `disabled` pe arbore murdar rămâne permis.
- **JSON-ul ABAB (audit #35 obs. 2):** `--latency` e acceptat doar cu sha egal cu `SPLITS[split]['latency_sha256']`, fixat printr-un commit de pin după jobul V-01c-2b-3 (acum `None` ⇒ refuz; pe DEV-synth mereu refuz). Formatul fixat acum, pe care trebuie să-l scrie jobul V-01c-2b-3:
  - `step = "V-01c-2b-3"`; `protocol` = exact `{order: ABAB, n_warmup: 30, n_frames: 200, n_repeats: 1, cuda_synchronize: true, torch_num_threads: 8, env_threads: {OMP, MKL, OPENBLAS = "8"}, baseline: "uem_dd_official_z1", candidate: "arm_deployed_alone", deploy_cpu_included: true}`;
  - `manifest_sha256` = manifestul DEV-real; `frame_ids` = primele 200 de cadre ale manifestului, în ordine; `worker_git_sha` + `worker_git_dirty = false`; `device` CUDA; `code_sha256` cu modulele brațelor egale cu pin-urile;
  - `arms` ⊇ {`voi_K41`, `voi_K18`, `band`} și ⊆ acestea + `uniform_K41`. Pe fiecare braț: `samples_a_ms` / `samples_b_ms` (200 + 200, finite, > 0) plus `p50/p95_{a,b}_ms` și `ratio_p50/p95`. Analizorul **recalculează** percentilele din eșantioane (ca `LatencyStats.from_samples`) și refuză orice valoare declarată care diferă (toleranță relativă 1e-9). Raporturile folosite sunt cele recalculate.
  - Consecință pentru V-01c-2b-3: `profiling.abab_compare` trebuie să expună eșantioanele pe cadru (adăugare compatibilă, de făcut în pasul ABAB).
- **Self-test, verificări noi (14):** grilele pe split; tabelul de adevăr `gate_run` (8 cazuri); `operating_point` / `teq_diag` reale pe grila de 101 (monoton, infezabil la 4 ⇒ 10.0, creștere peste 4 ⇒ 7.5; audit #37 obs. 3); **F:** aceleași hărți prin `make_record` pe 101 ⇒ primele 49 de intrări identice la bit pe 7 hărți × 48 de cadre, aceleași `t_eq` / teste / verdicte ca pe 49; **G:** un braț `ref + 7` e `INFEASIBLE` ⇒ C4 `GRID_EDGE` pe 49 și `t_eq = 9.0` (fezabil, `t_eq_moved_by_extension`) pe 101; grilă greșită / prefix greșit refuzate; cheile Forge; header-e DEV-real (6 mutații: driver nefixat, fără R1 e, grila 49 pe DEV-real, sha `grid_v01c`, pin de modul schimbat, `arm_grid` pe DEV-synth); ABAB (22 de mutații de format prinse, pin absent / greșit / pe DEV-synth refuzat).
- **Mutații de cod (5/5 prinse):** fără refuzul modului pe split-ul decisiv, grila fixă `cal_grid()` în loader, raporturi ABAB nerecalculate, prefix calculat pe grila completă, fără cheile R1 obligatorii.
- **Regresie DEV-synth:** `cmd_run --split dev-synth --mode disabled`, cu ieșirea în `/tmp`, dă afirmații, verdicte și puncte de operare identice la bit cu `METHOD-H-v1-dev-synth.json` (`e7c3b311…`, neatins). Excesul FP la punctul de sub `t_eq` e 143–611 pe brațele desfășurabile fezabile (11 la `oracle_K41`), cu pas 1/8, deci `t_eq` e strâns pe DEV-synth.
- **Integritate:** 0 cadre DEV-real (am citit doar lista de id-uri a manifestului DEV-real, pentru formatul ABAB), 0/20 configurații, 0 joburi GPU, 0 run-uri Forge. `verify_hashes` OK (`cf71407d…` / `c30e5983…`).
- **Pașii următori:** (2) driverul DEV-real pe `arm_grid()` cu R1 (d) față de `z1-roi` și R1 (e) pe 8 cadre DEV-synth; (3) jobul ABAB V-01c-2b-3 în formatul de mai sus; (4) rularea DEV-real, commit-ul de pin (shard-uri + driver + ABAB), apoi `run --split dev-real --mode online`.

## AMD-METHOD-V-01c-3c (2026-12-17, Claude Opus `xhigh`, iter #39): driverul DEV-real al celor 11 brațe pe `arm_grid()`, cu R1 (d) față de `z1-roi` și R1 (e) pe 8 cadre DEV-synth auditate, comis înaintea oricărui cadru DEV-real
- **Stare:** pre-declarat; de ratificat Gemini + Astra. Aplică pasul 2 din AMD-METHOD-V-01c-3a. Regula H-v1 (afirmații, `δ`, teste, Holm, gărzi, brațe) **nu se schimbă**. `scripts/method_v01c_arms.py`: sha `2b7cf6f8…` (driverul DEV-synth, fixat prin `git show 913b176:`) → **`e71d17c4…`**, self-test **40/40** (~42 s, CPU, model-substitut de fuziune, fără checkpoint), mutații de cod **6/6** prinse.
- **Codul pe cadru nu se schimbă:** `frame_arms` e identic; `process_frame` doar grupează trecerea grosieră `z_low` + `frame_arms` și e singura cale pentru cadrele DEV-real și pentru cadrele R1 (e). Restul producătorului (`arms.py`, `fusion.py`, `value_maps.py`, `windows.py`, `tau.py`, `zoom_oracle.py`, `g_maps.py`, `frame_records.py`, `method_v01b_capture.py`) trebuie să aibă sha-ul din header-ul shard-ului DEV-synth fixat, verificat înaintea lucrului pe GPU (altfel refuz).
- **Split și parametri:** manifestul DEV-real `09fddecb…` (229 de cadre), 4 shard-uri contigue în ordinea manifestului (57 / 57 / 58 / 57, `plan_sha256 1fe8d45f…`), parametrii fold-ului `final` din V-01b-fit (`4e1ccbec…`, pre-declarați în AMD-METHOD-V-01a), deci 0 parametri potriviți pe DEV-real. Înregistrările sunt pe `grid_v01c.arm_grid()` (101 praguri); header-ul păstrează cheia `cal_thresholds` (contractul `check_arm_shards`), plus `grid`, `n_prefix`, `split`, `fold`, `r1e_source`, `r1d_source`.
- **R1, oprire imediată la orice eșec (exit 2, se scrie doar JSON-ul worker-ului):**
  - **(e) primul, înaintea citirii oricărui cadru DEV-real:** cele 2 cadre R1 ale shard-ului DEV-synth fixat `k` (8 cadre pe 4 shard-uri), cu parametrii fold-ului orașului ca în rularea auditată, trec prin `process_frame` pe `arm_grid()`. Fiecare înregistrare de braț tăiată la primele 49 de praguri, plus selecția, grupurile și numărul de forward-uri = înregistrarea din shard-ul fixat (JSON exact, NaN == NaN). Se exclud doar cele 10 chei de timp (`*_ms`); self-test-ul verifică faptul că ele sunt exact cheile `ms` ale unei înregistrări reale fixate. O cheie prezentă doar pe o parte = nepotrivire.
  - **(a)–(c)** neschimbate, pe primele 2 cadre DEV-real ale fiecărui shard.
  - **(d)** baseline-ul H-v1: `g2_d1_oracle_resolution._score_frame` (`z = 1`, roi-exact, pragurile D1 `stored_thresholds(t*)`, `t*` la indexul 65) recalculat = înregistrarea D1 `z1-roi` cu sha fixat (`206b1334…`) a cadrului, pe toate cheile (timpul exclus). Header-ul `z1-roi` se verifică: manifest, worker curat, `z`, mod, `t*`, grilă.
  - `all_ok` cere R1 a–e prezente și toate adevărate.
- **Încercări eșuate pe Forge (audit #38 obs. 1):** orice încercare care nu se termină cu un shard verificat (oprire R1, worker căzut, verificări de shard picate) se loghează ca `negative` (tag `attempt-failed`, doar chei de integritate, verificate orb). Așa nu se poate alege o rulare favorabilă dintre mai multe încercări. `shard` acceptă doar `--mode online` / `offline`, deci nicio rulare `disabled` invizibilă.
- **Orb (R3):** sumarul Forge are doar integritate, cost, geometrie și latență (`blind_ok`; `R1e_ok` inclus). Statisticile de rezultat vin doar din `method_v01c_analyze.py run --split dev-real --mode online`, după commit-ul de pin.
- **Self-test, verificări noi:** pin-urile = cele ale analizorului (manifest, director, `z1-roi`, shard-uri DEV-synth, `grid_v01c`) și = `worker-*.json`; planul pe lista reală de id-uri DEV-real (fără cadre citite); R1 (e) pe substitut (grila lungă tăiată = grila scurtă; prinde FP, selecție, forward-uri, cheie în plus; ignoră doar timpul; refuză lungimi greșite); R1 (e) pe o înregistrare DEV-synth reală extinsă la 101 (prefix egal, modificare la pragul 49 prinsă, modificare după prefix ignorată prin construcție, `v_h` + 1 ulp prins); sursele R1 (e) = 8 cadre auditate distincte; R1 (d) pe înregistrările `z1-roi` reale (1 ulp, `n_windows`, cheie lipsă prinse); header-ul acceptat de `check_arm_shards` cu driverul fixat și refuzat fără pin, cu alt pin, fără R1 e, cu R1 e fals sau pe grila de 49; upload-ul Forge cap-coadă pe split-ul DEV-real cu grila de 101 (inclusiv `negative_reason`) și upload-ul `negative`, cu gărzile lor.
- **Independent de starea pin-ului (audit #38 obs. 1):** self-test-ul cere ca analizorul să aibă fie niciun pin, fie exact sha-ul acestui fișier, iar acceptarea / refuzul se testează pe configurații explicite. Deci pin-ul driverului în analizor se poate face **înaintea** jobului GPU, fără să schimbe driverul.
- **Mutații de cod (6/6 prinse, fiecare în propriul spațiu de lucru umbră, arborele real nescris):** tăierea prefixului anulată, o cheie non-timp (`n_forward_shared`) trecută la timp, `all_ok` fără R1 e, R1 (d) pe intersecția cheilor, R1 (e) fără verificarea lungimilor, upload-ul `negative` fără garda oarbă.
- **Neacoperit de self-test (doar pe GPU, verificat prin citirea codului):** ordinea „R1 (e) înaintea primului cadru DEV-real” și oprirea imediată din `worker`; refuzul la fișiere de producător schimbate nu e exercitat de o mutație (fișierele sunt neschimbate). Estimarea `plan` (~2.4 h pe shard) nu include cele 2 cadre R1 (e) (~+200 s pe shard).
- **Integritate:** 0 cadre DEV-real (doar lista de id-uri a manifestului și înregistrările `z1-roi` fixate), 0/20 configurații, 0 joburi GPU, 0 run-uri Forge. `verify_hashes` OK (`cf71407d…` / `c30e5983…`).
- **Pașii următori:** (1) commit de pin: `SPLITS['dev-real']['producer_sha256'][DRIVER] = e71d17c4…`, verificat = `git show <commit>:scripts/method_v01c_arms.py`, înaintea oricărui job GPU; (2) cele 4 joburi DEV-real (`--mode online`); (3) jobul ABAB V-01c-2b-3 (eșantioane pe cadru din `profiling.abab_compare`), cât timp rulează sau după; (4) pin-ul shard-urilor + ABAB, apoi `run --split dev-real --mode online`.

## PIN-METHOD-V-01c-3c (2026-12-17, Claude Opus `xhigh`, iter #40): sha-ul driverului DEV-real fixat în analizor înaintea oricărui job GPU
- **Stare:** commit doar de pin (plus adaptarea self-test-ului de mai jos); aplică pasul 1 din AMD-METHOD-V-01c-3c și audit #38 obs. 1 / audit #39. Regula H-v1, driverul, modulele brațelor, `eval/` și `manifests/` **nu se schimbă**.
- **Pin:** `SPLITS['dev-real']['producer_sha256']['scripts/method_v01c_arms.py']`: `None` → **`e71d17c4…`** = `git show d51bfd9:./scripts/method_v01c_arms.py` = fișierul din arbore. Shard-urile DEV-real și JSON-ul ABAB rămân `None` (commit-uri de pin după rulări). Analizorul: sha `62e88dd1…` → **`84fd7492…`**.
- **Self-test-ul analizorului nu era independent de starea pin-ului** (predarea iter #39 prevedea 52/52 neschimbat; real: 51/52). Verificarea `devreal_driver_unpinned_refused` presupunea `None` în `SPLITS`. Am mutat-o pe o configurație explicită cu driverul `None`, am adăugat `devreal_driver_pin_eq_file` (pin = fișierul driverului din arbore, deci orice modificare ulterioară a driverului pică self-test-ul) și, în mutațiile loader-ului DEV-real, `driver_header_ne_pin` (header cu alt sha ⇒ refuz) lângă `driver_unpinned` (acum pe configurație explicită). Rezultat: **53/53** (~66 s). Verificarea nouă dă `False` pentru pin `None`, alt sha și sha-ul driverului DEV-synth `2b7cf6f8…`.
- **Driverul:** self-test **40/40** (~39 s) fără nicio modificare (`analyzer_driver_pin_none_or_self` trece pe starea fixată).
- **Integritate:** 0 cadre DEV-real, 0/20 configurații. `verify_hashes` OK (`cf71407d…` / `c30e5983…`). Joburile DEV-real pornesc de pe acest commit, pe arbore curat.
- **Constrângere pe durata rulării (`code_free_diff`):** între commit-urile worker-ilor celor 4 shard-uri nu are voie să apară nicio modificare de cod (`scripts/`, `src/`, …). Deci codul ABAB (V-01c-2b-3) **nu se comite** cât timp un shard DEV-real e `pending` / `running`; doar `coord/`.

## AMD-METHOD-V-01c-2b-3 (2026-12-17, Claude Opus `xhigh`, iter #41): driverul ABAB al brațelor desfășurate singure pe DEV-real, comis înaintea jobului de latență
- **Stare:** pre-declarat; de ratificat Gemini + Astra. Aplică §Latență din AMD-METHOD-V-01c-3, în formatul fixat de AMD-METHOD-V-01c-3b. Regula H-v1, analizorul, driverul brațelor și modulele brațelor **nu se schimbă**.
- **Shard-urile DEV-real sunt gata** (citit doar integritatea): 4/4 joburi `done`, exit 0, `all_ok`, R1 a–e `True`, `worker_git_dirty = false`. Commit-urile worker-ilor sunt `f229bb3` (shard 0) și `5b1140a` (1–3), cu diff doar în `coord/`. Forge: `j9jfflq1`, `0siv977i`, `x8nrhi7g`, `uhbpz33y`. Commit-ul de cod de aici vine după shard-ul 3, deci `code_free_diff` dintre worker-i nu e atins.
- **Cod:**
  - `scripts/method_v01c_abab.py` (nou, sha `ed98e318…`, self-test **25/25**, ~50 s pe CPU), mutații de cod **6/6** prinse;
  - `src/roadobs/profiling.py` `96603eb0…`: `ABABResult` expune `samples_a_ms` / `samples_b_ms` pe repetare. Adăugare compatibilă, cu câmpuri cu valoare implicită; `selftest`-ul modulului verifică faptul că eșantioanele reproduc statisticile. Fișierul nu e fixat nicăieri.
- **Protocolul** = `method_v01c_analyze.LAT_PROTOCOL`, verificat egal în self-test. Un singur job, câte un `abab_compare` pe braț, cu A recronometrat lângă fiecare braț. Ordinea: `voi_K41`, `voi_K18`, `band` (C1 / C2), apoi `uniform_K41` (informativ). 30 de cadre de warm-up, apoi primele 200 de cadre ale manifestului, în ordine, citite fără etichete.
  - **A** = `UEMDDRunner.score` (`test_step` upstream, `z = 1`, 45 de ferestre, verificat la fiecare apel) + harta llr adusă în memoria host-ului.
  - **B** = brațul singur, fără etichetă: `coarse_pass`, `zoomed_input`, `coarse_context`, `select_arms((braț,))`, `arm_maps`. Sunt funcțiile din `process_frame`, în aceeași ordine, cu harta fuzionată pe host. `deploy_cpu_ms` intră în timp. Pe fiecare apel se verifică `4 + K ≤ 45` și costul (lista de costuri pe cadru intră în JSON).
  - **Thread-uri:** `job` pornește worker-ul cu `OMP / MKL / OPENBLAS_NUM_THREADS = 8` în mediu (înaintea încărcării numpy / torch), iar worker-ul apelează `torch.set_num_threads(8)`. Ambele se verifică, altfel refuz. `cv2.getNumThreads()` doar se înregistrează: nu face parte din protocol.
  - **Precizare:** în A, aducerea hărții pe host (~ms la 7–22 s pe cadru) e adăugată pentru simetrie: A și B se termină amândouă cu harta nativă în host, adică intrarea evaluatorului.
- **Paritate înaintea oricărei cronometrări** (tot-sau-nimic): pe primele 2 cadre ale manifestului, B pentru fiecare braț măsurat trebuie să fie identic la bit cu același braț din `process_frame`: harta fuzionată, masca fină, costul și ferestrele. A trebuie să aibă exact 45 de ferestre. `process_frame` cere eticheta (brațul oracol + înregistrările), deci aceste 2 cadre se citesc cu etichetă, iar înregistrările se aruncă fără să fie citite. Un eșec ⇒ exit 2 și încercare `negative`.
- **Acceptare:** `job` acceptă JSON-ul doar dacă `method_v01c_analyze.validate_latency` îl acceptă (percentilele și raporturile recalculate din eșantioane) și dacă trec verificările de aici: brațele = lista măsurată, paritatea, thread-urile, costurile ≤ 45 și pin-urile producătorului DEV-real = fișierele. Orice încercare fără un JSON validat se loghează pe Forge `negative` (`attempt-failed`). Așa nu se poate alege o măsurare favorabilă dintre mai multe încercări. `job` acceptă doar `--mode online` / `offline`.
- **Forge:** stage `debug`. Se loghează doar timp, VRAM, cost și paritate (`blind_ok`), plus JSON-ul ca artefact și tabelul pe cadru (200 de rânduri). Numărătoarea 200/200 = cadrele protocolului.
- **Cost estimat:** ~4 h dacă A ≈ 10 s pe cadru, ~7.5 h dacă A ≈ 22 s (cum a ieșit `lat_ms` pe D1 `z1-roi`). Jobul primește `--timeout-min 720`.
- **Self-test, ce verifică:**
  - pin-urile: protocolul / pasul / brațele = analizorul, `N_DD` = bugetul ferestrelor, manifestul, pin-urile producătorului = fișierele, iar o modificare e prinsă;
  - tabelul de adevăr al thread-urilor; cadrele cronometrate = primele 200;
  - eșantioanele brute din `abab_compare`;
  - paritatea pe modelul-substitut la geometria reală, pe cele 4 brațe (costuri 45 / 22 / 5 / 44), cu 3 martori negativi prinși: alt fold doar în B, forward nedeterminist, hartă la 1 ulp cu aceleași ferestre;
  - `measure_arm` cap-coadă pe substitut;
  - JSON-ul acceptat de analizor, cu 12 mutații refuzate;
  - upload-ul Forge și upload-ul `negative` cap-coadă pe `ForgeRun(mode="disabled")`, cu gărzile lor.
- **Mutații de cod (6/6 prinse):** statisticile lui B luate din A, poarta de paritate scoasă, costuri neînregistrate, paritate doar pe cost, cadre decalate cu 1, thread-urile torch ignorate.
- **Regresie:** analizorul **53/53**, driverul brațelor **40/40**, `profiling selftest` OK, `verify_hashes` OK (`cf71407d…` / `c30e5983…`).
- **Integritate:** 0 statistici de rezultat citite, 0/20 configurații. Am citit doar `result.json`-urile cozii, `worker-*.json`, liniile R1 / progres / `Logged to Forge` din loguri, sumarul Forge orb al shard-ului 0 (timp / cost) și `lat_ms` (cheie de timp) din baseline-ul `z1-roi`.
- **Pașii următori:**
  1. jobul ABAB (P1, prin coadă);
  2. commit-ul de pin al shard-urilor DEV-real (audit #39 obs. 1–2), care se poate face cât rulează ABAB-ul: worker-ul verifică arborele doar la pornire, iar `job` cere arbore curat abia la upload;
  3. pin-ul JSON-ului ABAB, după job;
  4. `method_v01c_analyze.py run --split dev-real --mode online --latency <JSON>`.
- **Completare (iter #41, după pornirea jobului, înaintea oricărei latențe măsurate):** jobul `P1-20261217T204408Z-claude-METHOD-V01c-2b-3-abab-devreal` rulează pe `14f6cc8`, pe arbore curat. Thread-urile sunt ok: mediul 8 / 8 / 8 și torch 8; cv2 are 16, doar înregistrat. Paritatea e `True` pe ambele cadre, pe toate cele 4 brațe, cu costuri 45 / 22 / 7–6 / 44. Un cadru de paritate a durat ~1m55s, deci A poate fi peste estimarea de 22 s. **Regula de rezervă, fixată acum:** dacă jobul atinge limita de 720 min sau cade după paritate, încercarea e `negative`. Reluarea, o singură dată, folosește exact același cod, fără `uniform_K41` (informativ), prin `--arms` adăugat într-un commit separat. Nu se scurtează warm-up-ul și nici numărul de cadre ale protocolului. Decizia de reluare se ia doar după starea jobului (timeout / crash), niciodată după o latență.

## PIN-METHOD-V-01c-3-devreal · 2026-12-18 · Claude Opus (`xhigh`) iter #42 · intrările verdictului decisiv H-v1 fixate

- **Ce se fixează** (commit doar de pin, în `scripts/method_v01c_analyze.py`, înaintea oricărei rulări a analizorului pe DEV-real):
  - `SPLITS['dev-real']['arms_shards']` = `{0: 2c8200e5…, 1: 4952b4d7…, 2: 6078429a…, 3: dc9f1a14…}` (57 + 57 + 58 + 57 = 229 de cadre);
  - `SPLITS['dev-real']['latency_sha256']` = `e2d728f0a142db09…` (JSON-ul ABAB V-01c-2b-3).
- **De ce acum:** shard-urile s-au terminat în iter #41, iar jobul ABAB a ieșit cu exit 0 la 2026-12-18T03:04Z. Pin-ul înaintea verdictului închide audit #39 obs. 1–2: analizorul nu mai poate primi alte fișiere decât cele produse de joburile verificate.
- **Lanțul de proveniență verificat (sha-uri complete, nu prefixe):** fișier = `worker-*.json` = Forge (`shard_sha256` / `abab_json_sha256`); jobul din header = `queue/done/` = Forge; `worker_git_sha` curat și identic în header, coadă și Forge. În coadă sunt 5/5 joburi `*devreal*` în `done` și 0 în `failed`. Pe Forge, din 2026-12-17T12Z, sunt exact 5 run-uri: `j9jfflq1`, `0siv977i`, `x8nrhi7g`, `uhbpz33y`, `7ppgqfpv`.
- **Notă de semantică Forge:** `git_sha` pe Forge e HEAD-ul de la upload (`5b1140a` pentru shard-ul 0, `dc6f822` pentru ABAB), iar `worker_git_sha` e commit-ul care a produs datele (`f229bb3`, respectiv `14f6cc8`). Diferențele dintre ele sunt doar în `coord/`.
- **Latența (ce s-a văzut):** raporturile ABAB apar în logul jobului și sunt statistici de timp, nu de rezultat. Nicio decizie nu depinde de ele: protocolul era fixat (`LAT_PROTOCOL`), regula de rezervă privea doar starea jobului, care nu s-a declanșat, deci nu există reluare. **Observație pentru auditori:** p50 al lui A (același baseline UEM D-D `z = 1`) variază între blocurile de brațe: 14.6 s / 8.7 s / 9.5 s / 19.6 s, iar `band` are p95_A = 22.2 s. Throughput-ul vGPU a derivat de ~2.2× în cele 6.3 h. A și B sunt intercalate în același bloc, deci raporturile rămân comparabile, dar raportarea finală trebuie să menționeze deriva.
- **Self-test analizor 53 → 55:** pin = fișiere = worker JSON-uri; JSON-ul ABAB fixat trece prin `load_latency`; refuzurile „nefixat” trec pe configurații explicite. 3/3 mutații de pin prinse. ABAB 25/25 și brațe 40/40 neschimbate, `verify_hashes` OK.
- **Pasul următor:** `method_v01c_analyze.py run --split dev-real --mode online --latency results/method/v01c/abab/METHOD-V-01c-2b-3-abab-devreal.json` (RES-METHOD-H-v1-dev-real, decisiv), pe arbore curat.

## RES-METHOD-H-v1-dev-real · 2026-12-18 · Claude Opus (`xhigh`) iter #43 · verdictul **decisiv** H-v1: C1 `FAIL`, C2 `FAIL`, C3 `FAIL`, C4 `PASS` ⇒ H-v1 respinsă

- **Rulare:** `scripts/method_v01c_analyze.py run --split dev-real --mode online --latency results/method/v01c/abab/METHOD-V-01c-2b-3-abab-devreal.json`, arbore curat `b0ce392`, analizorul `dc697438…` (fixat în iter #42, neschimbat), CPU cu `CUDA_VISIBLE_DEVICES=""` (fără coadă GPU: `run` nu importă torch), exit 0, 3.7 s. Imediat înainte: self-test **55/55**, `verify_hashes` OK (`cf71407d…` / `c30e5983…`).
- **Ieșire:** `results/method/v01c/METHOD-H-v1-dev-real.json`, sha `4bb6f59c5b261dfb19d8d31e0565fd662f7ec24a0d0d82ff247667fe01f8ef2f`; log `results/method/v01c/logs/analyze_devreal_iter43.log`; Forge [`sch6zbg9`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/sch6zbg9).
- **Intrări = pin-urile:** shard-uri `2c8200e5…` / `4952b4d7…` / `6078429a…` / `dc9f1a14…`, ABAB `e2d728f0…`, baseline `z1-roi` `206b1334…` (`t*` = −4.508). Sanity 4/4 (229 cadre, 51 secvențe, 196 componente mici, 73 mari, `cap` 1496), abatere față de evaluatorul oficial `2.2e-16`. Toate cele 11 brațe au `t_eq` `OK` (niciun `GRID_EDGE`), cu `t_eq` identic pe prefixul de 49 (`t_eq_moved_by_extension = False` peste tot).
- **Punctele de operare** (baseline UEM D-D `z = 1` la `t*`: F1 0.474, `recall_small` 0.377, `recall_large` 0.792, AP 0.783, 0.59 FP/cadru; Δ în pp față de baseline):

  | Braț | `t_eq` | F1 | ΔF1 | `recall_small` | Δ`rS` | `recall_large` | ΔAP | cost | FP la `t̃` / baseline |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `voi_K41` | 2.0 | 0.396 | −7.8 | 0.250 | −12.6 | 0.731 | −5.6 | 45 | 2.43× |
  | `unc_K41` | 1.875 | 0.400 | −7.3 | 0.256 | −12.1 | 0.735 | −5.5 | 45 | 2.26× |
  | `const_K41` | 1.625 | 0.422 | −5.1 | 0.282 | −9.5 | 0.750 | −3.7 | 45 | 1.83× |
  | `uniform_K41` | 1.25 | 0.459 | −1.5 | 0.353 | −2.4 | 0.771 | −3.4 | 44 | 1.32× |
  | `sahi` | 2.0 | 0.388 | −8.5 | 0.251 | −12.5 | 0.705 | −6.3 | 29 | 2.07× |
  | `voi_K18` | 3.0 | 0.307 | −16.6 | 0.151 | −22.5 | 0.628 | −11.6 | 22 | 3.62× |
  | `unc_K18` | 3.0 | 0.299 | −17.5 | 0.149 | −22.7 | 0.606 | −11.3 | 22 | 4.39× |
  | `const_K18` | 2.25 | 0.341 | −13.3 | 0.192 | −18.4 | 0.672 | −7.4 | 22 | 2.87× |
  | `band` | 2.25 | 0.356 | −11.8 | 0.227 | −15.0 | 0.635 | −31.5 | 7.1 | 2.49× |
  | `uniform_K18` | 3.875 | 0.194 | −27.9 | 0.087 | −29.0 | 0.384 | −20.1 | 20 | 8.10× |
  | `oracle_K41` | 1.375 | 0.443 | −3.0 | 0.327 | −4.9 | 0.767 | −14.3 | 35.0 | 1.50× |

- **Verdictele, exact ca la ieșire:**
  - **C1 `FAIL`:** `voi_K41` vs. baseline: F1 −7.8 pp (IC95 [−13.1, −2.4]), `recall_small` −12.6 pp ([−17.6, −7.8]), `p_Holm` = 1. Pică și gărzile AP (−5.6 pp) și `recall_large` (−6.1 pp).
  - **C2 `FAIL`:** ambele brațe sunt eligibile ca cost (22 / 7.1 ≤ 22.5), dar non-inferioritatea pică: `voi_K18` F1 −16.6 pp ([−22.4, −11.0]), `band` −11.8 pp ([−15.9, −7.3]).
  - **C3 `FAIL`:** niciun test din 8 nu trece. `voi` ≈ `unc` (|Δ| ≤ 0.9 pp, toate IC95 conțin 0); `voi` e **sub** `const` pe `recall_small`: −3.1 pp la K41 ([−4.7, −1.8]) și −4.1 pp la K18 ([−8.2, −0.5]). Aceeași direcție ca pe DEV-synth.
  - **C4 `PASS`, doar prin K18:** `voi_K18` vs. `uniform_K18`: F1 +11.3 pp ([+6.7, +15.6]), `recall_small` +6.4 pp ([+3.4, +9.7]), `p_Holm` < 0.025, gărzi ok (ΔAP +8.5, Δ`recall_large` +24.4). La K41, `voi` **pierde** față de `uniform`: F1 −6.3 pp ([−9.6, −3.3]), `recall_small` −10.3 pp. Regula (pereche oarecare cu un test trecut și gărzi ok ⇒ `PASS`) e aplicată ca atare. **Limita de citire:** `uniform_K18` e cel mai slab braț din tabel, iar `voi_K18` rămâne la −16.6 pp F1 sub baseline. C4 nu susține metoda față de UEM D-D.
- **Latența:** condițiile ABAB se aplică doar unei afirmații care trece calitatea (`PASS_FWD_ONLY` / `PASS`), deci nu au intrat în C1 / C2. Pentru raport: raporturi p50 / p95 față de baseline = `voi_K41` 1.07 / 1.07, `voi_K18` 0.56 / 0.58, `band` 0.20 / 0.21, `uniform_K41` 0.98 / 0.99, cu deriva vGPU din PIN-METHOD-V-01c-3-devreal.
- **Consecința după regulă (§Rezumatul H-v1):** Plan A-lite (b) nu e susținut (C1), Plan A-lite (a) nu e susținut (C2), mecanismul `τ` nu e susținut (C3). **H-v1 e respinsă pe split-ul decisiv.** Nimic nu se reia și nimic din regulă nu se schimbă (gărzi, `δ`, praguri, brațe). Configurații DEV-real: **11/20 consumate** (cum s-a pre-declarat), rămân 9.
- **Citire informativă (post-hoc, nu e afirmație):**
  - **Plafonul H-v1 e sub baseline pe date reale:** niciun braț `z = 2`, nici oracolul (−3.0 pp F1, ferestre pe GT), nu atinge UEM D-D `z = 1`. Pierderea nu vine din selector, ci din calea comună `z = 2` + fuziune + `affine@z2`. E inversul DEV-synth, unde toate brațele K41 câștigau +13–14 pp F1.
  - **Concentrarea ferestrelor strică pe real:** la K41, ordinea e `uniform` (suprapunere medie 2.6) −1.5 pp > `const` (5.5) −5.1 pp > `unc` / `voi` (5.4 / 5.0) −7.3 / −7.8 pp. `uniform_K18` (acoperire unică la `z = 2`, suprapunere 1.0) e cel mai slab: −27.9 pp F1, 8.1× FP la `t̃`.
  - **Ipoteză plauzibilă, netestată:** pe LaF real, UEM la `z = 2` produce mult mai multe FP pe drum decât la `z = 1`, iar media pe ferestre suprapuse doar compensează parțial. Calibrarea `affine@z2`, fitată pe DEV-synth, nu se transferă: la `t̃` FP/cadru e 1.3–8.1× baseline-ul.
- **Ce NU fac:** nicio ajustare pe DEV-real și nicio H-v2 fără pre-înregistrare separată. **Direcția o decide consiliul** (Gemini + Astra, apoi Artur):
  - **(A)** o H-v2 pre-înregistrată, cu mecanismul fixat înaintea oricărei citiri noi pe DEV-real (de exemplu harta `z = 1` în afara ferestrelor și o fuziune / calibrare `z = 2` care nu depinde de DEV-synth), din cele 9 configurații rămase;
  - **(B)** închiderea METHOD cu rezultat negativ, raportat ca atare, și trecerea la ablațiile obligatorii + validarea FlowCLAS, cu analiza „de ce `z = 2` nu se transferă de la sintetic la real” ca rezultat central (direcția Plan D din PREREG).
  - **Recomandarea mea: (B), precedată de un diagnostic pre-declarat al sursei FP la `z = 2` pe DEV-real (informativ, fără configurații noi).** Motivul: oracolul e sub baseline, deci nicio selecție nu salvează H-v1 cu fuziunea actuală. O H-v2 ar schimba fuziunea / calibrarea, adică ar fi o metodă nouă evaluată pe un split deja văzut.
- **Integritate:** au fost citite doar intrările fixate. HOLDOUT, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/` și `manifests/` sunt neatinse. 0 joburi GPU.

## AMD-METHOD-DIAG-01 · 2026-12-18 · Claude Opus (`xhigh`) iter #44 · diagnosticul pre-declarat al sursei FP la `z = 2` pe DEV-real (informativ, 0 configurații noi), comis înaintea oricărei citiri noi a înregistrărilor DEV-real și înaintea oricărui cod / job GPU

- **Motiv:** auditul iter #43 (`coord/REVIEWS/auto-iter043-audit.md`, obs. 3) cere ca diagnosticul recomandat în RES-METHOD-H-v1-dev-real să fie pre-declarat și comis înaintea oricărei citiri noi. Diagnosticul servește ambele direcții, (A) și (B), și **nu** le tranșează. Decizia rămâne la consiliu și la Artur.
- **Ce e deja public (fără citire nouă):** tabelul RES-METHOD-H-v1-dev-real (inclusiv `t_eq` pe braț și suprapunerea medie 1.0–5.5) și D1 `z2-roi` (+3.3 pp F1 față de `z = 1`, DEC-006). Plus geometria, calculată din `windows.WINDOW` / `STRIDE` (518 × 1036, pas 140), fără date: baseline-ul `z = 1` (45 de ferestre) mediază **mediana 9 / max 45** ferestre pe pixel, iar `z = 2` exhaustiv (276) mediana **18 / max 32**. Brațele K41 / K18 mediază 1–5. Întrebarea: de unde vin FP-urile brațelor `z = 2` pe real (harta grosieră `z_low`, multiplicitatea mică a ferestrelor fine, marginile ferestrelor, calibrarea), când `z = 2` exhaustiv câștigă?
- **Hărțile (în memorie, niciuna pe disc), pe toate cele 229 de cadre DEV-real (`laf_train_g2_stride5_229`, `09fddecb…`), fără selecție de cadre:**
  - `g_a`, pentru toate cele 11 brațe (niciun braț ales după date): calea fixată `method_v01c_arms.process_frame`, importată nemodificată (`e71d17c4…`), cu parametrii fold-ului `final` (`4e1ccbec…`).
  - `s_1`: baseline-ul H-v1 (UEM D-D `z = 1`, roi-exact), aceeași cale ca R1 (d) (`g2_d1_oracle_resolution._score_frame`).
  - `s_X`: `z = 2` exhaustiv pe ROI, aceeași cale (`_score_frame(z = 2, roi-exact)` = D1 `z2-roi`). Varianta calibrată e `g_X = e_2 · s_X + b_2` (`affine@z2`).
- **Porți de paritate (tot-sau-nimic, pe fiecare cadru, înaintea oricărei statistici; la eșec ⇒ exit 2 + Forge `negative`):**
  - **P-a:** pentru fiecare braț, `make_record(g_a, lbl, [t_eq(a)])` e identic (JSON exact, NaN == NaN, chei de timp excluse) cu intrarea `seg` a shard-ului fixat la indicele `t_eq(a)` din `arm_grid()`, iar `bc` e identic. `t_eq(a)` se citește din ieșirea H-v1 fixată (`4bb6f59c…`).
  - **P-1:** `make_record(s_1, lbl, [t*])` = înregistrarea fixată `z1-roi` (`206b1334…`) la indicele 65.
  - **P-X:** `make_record(s_X, lbl, [t*])` = înregistrarea D1 `z2-roi` fixată la indicele 65. Sha-urile celor 4 shard-uri (`bb95b3ea…`, `df2fa744…`, `39260587…`, `c36104b0…`) se fixează în script și trebuie să coincidă cu cele din `results/g2/d1/z2-roi/merged.json`, auditat în G2.
  - Pe lângă porți, din shard-urile fixate nu se citește niciun alt câmp.
- **Clasele de pixeli** (doar negativii ROI, `lbl == 0`, pentru fiecare braț `a`):
  - **Multiplicitatea `m_a(p)`:** minimul, pe cei 4 copii zoomed ai pixelului nativ `p`, al numărului de ferestre fine ale brațului care acoperă copilul. Se calculează pe CPU din dreptunghiurile selecției. Invariant verificat pe fiecare cadru: `m_a ≥ 1 ⇔ fine_a`. Clase: `coarse` (`m = 0`), `m = 1`, `m = 2`, `m ∈ [3, 4]`, `m ≥ 5`.
  - **Distanța la margine `d_a(p)`,** doar pe pixelii cu `m_a = 1`: distanța Chebyshev în px nativi (zoomed / 2) până la cea mai apropiată latură a singurei ferestre care îi acoperă. Laturile pe marginea cadrului zoomed nu contează (= ∞). Bin-uri: `[0, 16)`, `[16, 64)`, `≥ 64`.
- **Statisticile:**
  - **S1, unde (la punctul de operare real):** pentru fiecare braț, la `t_eq(a)`, prin instanțierea oficială (float16, `default_instancer`, `thresh_segsize` 50 al pistei OT). Fiecare componentă prezisă `c` primește ponderea `w_c = #{θ ∈ THRESH_SIOU : prec_pred_c < θ}`. Identitate verificată: `Σ_c w_c = Σ_θ fp_θ` al înregistrării fixate. Clasa componentei = clasa majoritară a pixelilor ei din ROI (la egalitate, clasa cu `m` mai mic). Se raportează cota din `Σ w` pe fiecare clasă și FP/cadru (`Σ w / (11 · 229)`) pe clasă, față de baseline 0.594.
  - **S2, multiplicitatea (aceiași pixeli, același prag):** la pragul calibrat comun `t = 0.93449` (`affine_z(z = 1)` de `t*`; `s_1 > t*` e echivalent), în float64, `FPR_M(K) = #{p ∈ K : M(p) > t} / #K`, pentru `M ∈ {g_a, g_X}` și `s_1 > t*`, pe aceleași clase `K` ale brațului `a`. Rapoartele: `ρ_X(a, K) = FPR_{g_a}(K) / FPR_{g_X}(K)` și `ρ_1(a, K) = FPR_{g_a}(K) / FPR_{s_1}(K)`. Pe `coarse`, `g_a = g_c`.
  - **S3, marginile (doar `m_a = 1`):** `FPR_{g_a}` pe bin-urile `d` și raportul `[0, 16)` / `≥ 64`. Același raport pentru `g_X` pe aceiași pixeli e controlul de poziție în cadru.
  - **S4, FP noi vs. moștenite:** la `t_eq(a)`, cota din `Σ w` pe componente fără niciun pixel comun cu o componentă prezisă a baseline-ului la `t*` cu `w > 0`.
  - **S5, transferul calibrării (pe tot ROI-ul, independent de braț):** `FPR(g_c > t) / FPR(s_1 > t*)` și `FPR(g_X > t) / FPR(s_1 > t*)` pe toți negativii ROI. E D2b pe DEV-real, pe scările calibrate.
- **Incertitudinea:** block-bootstrap pereche pe secvențe (51), 2000 de replici, seed 0, aceeași reeșantionare ca `eval/smiyc_wrapper.paired_block_bootstrap`. Rapoartele și cotele se recalculează din sume pe fiecare replică. IC95 percentilic.
- **Citirile pre-declarate (etichete informative, nu afirmații; pragurile de raport sunt cele D2b din PREREG):**
  - Raport: `PUTERNIC` dacă estimarea e ≥ 2× și limita inferioară a IC95 > 1; `ABSENT` dacă estimarea e în [0.8, 1.25]; altfel `INTERMEDIAR`. Cotă: `DOMINANT` dacă limita inferioară a IC95 > 0.5.
  - **L-coarse:** cota `coarse` din S1 e `DOMINANT` la `oracle_K41` și la `voi_K41` ⇒ sursa e harta `z_low`.
  - **L-mult:** `ρ_X(a, m = 1)` e `PUTERNIC` la `uniform_K18` și `uniform_K41` (geometrie independentă de conținut), iar ρ_X e descrescător punctual `m = 1 ≥ 2 ≥ [3, 4] ≥ 5+` ⇒ sursa e multiplicitatea mică (pierderea medierii pe ferestre).
  - **L-edge:** raportul S3 e `PUTERNIC` pentru `g_a` și `ABSENT` pentru `g_X` pe aceiași pixeli ⇒ artefacte de margine.
  - **L-new:** cota S4 e `DOMINANT` ⇒ FP-uri noi, nu FP-uri moștenite de la baseline.
  - **L-calib:** un raport S5 `PUTERNIC` sau < 0.5 ⇒ calibrarea fitată pe DEV-synth nu se transferă; `ABSENT` ⇒ se transferă.
  - Se raportează toate cele 11 brațe și toate etichetele, oricare ar fi rezultatul. Etichetele nu se exclud între ele.
- **Ce NU se face:**
  - nicio statistică F1 / recall / AP a vreunei hărți noi (`g_X` și `s_1` apar doar prin FP pe negativi, iar `s_X` la propriul `t_eq` e D1, deja raportat);
  - nicio schimbare a verdictului H-v1 și niciun parametru fitat pe DEV-real;
  - **configurațiile DEV-real rămân 11/20**, pentru că diagnosticul nu evaluează nicio configurație nouă;
  - orice H-v2 inspirată din diagnostic e **explorativă** pe DEV-real (audit #43 obs. 4); o confirmare cere un split nou sau HOLDOUT, decizia lui Artur.
- **Ordinea (fiecare pas e un commit separat):**
  1. acest amendament;
  2. `scripts/method_diag_fp_z2.py` (`shard` GPU + `analyze` CPU + `self-test` cu model de rezervă și cadre sintetice, cu mutații de cod), 0 cadre DEV-real;
  3. 4 joburi P1 prin `scripts/gpu_queue_runner.py`, `--mode online`, pe arbore curat, fără commit-uri de cod până la ultimul shard. Forge `debug`, cu tag `diagnostic`; încercările eșuate se loghează `negative`. Pe disc ajung doar numărători întregi pe cadru × hartă × clasă, în `results/method/diag/`;
  4. commit de pin al shard-urilor (fișier = worker = Forge = coadă, ca în PIN-METHOD-V-01c-3-devreal);
  5. `analyze` ⇒ RES-METHOD-DIAG-01.
- **Costul estimat (de confirmat la pasul 2):** 4 (grosier) + ~160 (forward-urile comune ale brațelor, M-18) + ≤ 276 (`s_X`) + 45 (`s_1`) forward-uri pe cadru, adică ~2–3 h pe shard. Timeout-ul se fixează la pasul 2.
- **Integritate:** în acest pas nu s-a citit niciun câmp nou din înregistrările DEV-real. S-au calculat doar sha-uri de fișiere și geometria ferestrelor. 0 joburi GPU. HOLDOUT, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/` și `manifests/` sunt neatinse.

## AMD-METHOD-DIAG-01a · 2026-12-18 · Claude Opus (`xhigh`) iter #45 · addendum la DIAG-01, comis împreună cu nucleul statistic al scriptului, înaintea oricărui cod GPU, job sau cadru DEV-real

- **Motiv:** auditul iter #44 (`coord/REVIEWS/auto-iter044-audit.md`) cere o măsură pre-declarată a fragmentării (obs. 3), comisă cel târziu odată cu scriptul, și corecturi de interpretare (obs. 1, 2). Tot aici se fixează precizările de implementare care nu erau scrise explicit în DIAG-01.
- **Pasul 2 se împarte în două commit-uri, ambele înaintea joburilor:**
  - **2a (acesta):** `scripts/method_diag_fp_z2.py` conține nucleul pe cadru (`frame_counts`: clase, margini, componente, numărători întregi), analiza (`analyze_frames`: sume, rapoarte, cote, bootstrap, etichete) și `self-test`. `analyze` refuză să ruleze până la commit-ul de pin (pasul 4). Nu există cod GPU.
  - **2b (următorul):** subcomenzile `shard` / `worker` (calea fixată `method_v01c_arms.process_frame` + `g2_d1_oracle_resolution._score_frame`), porțile P-a / P-1 / P-X, upload-ul Forge (`debug`, tag `diagnostic`, încercările eșuate `negative`) și timpul pe cadru măsurat pe un cadru DEV-synth.
- **S6, fragmentarea (nou, audit #44 obs. 3):** pentru fiecare braț `a` la `t_eq(a)` și pentru baseline (`s_1` la `t*`), pe componentele oficiale (aceeași instanțiere ca S1):
  - `Σw` = suma ponderilor S1 (= `Σ_θ fp_θ`);
  - `FPpix` = numărul de pixeli negativi (`lbl == 0`) din ROI-ul instanțierii aflați într-o componentă prezisă (după filtrul de 50 px).
  - Statistici: `φ(a) = (Σw_a / FPpix_a) / (Σw_1 / FPpix_1)` (componente FP ponderate pe pixel FP, raportat la baseline) și `ψ(a) = FPpix_a / FPpix_1` (pixeli FP, informativ). Același bootstrap, aceleași praguri de raport.
  - **L-frag:** `φ` e `PUTERNIC` la `oracle_K41` și la `voi_K41` ⇒ FP-urile în plus vin din fragmentare (mai multe componente FP pe pixel FP), nu din mai mulți pixeli FP. Se raportează `φ` și `ψ` pentru toate cele 11 brațe.
- **Precizări de implementare (fixate înaintea datelor):**
  - **Distanța la margine:** se calculează pe copiii zoomed acoperiți de exact o fereastră, ca distanța Chebyshev (zoomed) până la cea mai apropiată latură a acelei ferestre care nu e pe marginea cadrului zoomed. Valoarea nativă e minimul pe copiii cu acoperire 1, împărțit la 2. E definită exact pe pixelii cu `m_a = 1`.
  - **ROI-ul componentelor (S1 / S4 / S6)** e cel al instanțierii oficiale: `label < 255` după ce componentele GT sub 10 px devin void. S2 / S3 / S5 folosesc `lbl == 0`, cum scrie în DIAG-01.
  - **Legătura componente ↔ înregistrare:** `prec_pred` și `size_pred` se iau din intrarea `seg` a înregistrării care a trecut poarta, în ordinea etichetelor instanțierii. `size_pred` se verifică pe cadru, ca și identitatea `Σ w_c = Σ fp`.
  - **L-mult:** monotonia `m1 ≥ m2 ≥ m34 ≥ m5p` se cere pentru aceleași două brațe (`uniform_K18`, `uniform_K41`), pe clasele cu estimare finită, și minimum 2 clase. `uniform_K18` nu are `m5p` (max 4).
  - **L-edge și L-new** se raportează pe braț (toate cele 11), fără agregat.
  - **L-calib** pe fiecare raport S5: `NO-TRANSFER` dacă e `PUTERNIC` sau < 0.5, `TRANSFER` dacă e `ABSENT`, altfel `INTERMEDIAR`.
  - Un raport cu numitorul 0 pe tot split-ul e `UNDEFINED`. Replicile bootstrap cu numitor 0 se exclud (ca `paired_block_bootstrap`), iar numărul de replici valide se raportează. Cuantilele IC sunt exact cele ale wrapper-ului (`(1 − 0.95) / 2`).
- **Porțile, întărite pentru 2b (doar integritate):**
  - **P-a** compară, în plus, cheile la nivel de cadru ale înregistrării fixate: `selection`, `groups`, `n_forward_shared`, `n_windows_union`, `n_win_coarse`, `fold`.
  - **P-1 / P-X** compară toate cheile înregistrării `make_record(s, lbl, [t*])` produse de `_score_frame`, nu doar `seg`. `seg[0]` se compară cu `seg[65]` al înregistrării fixate, iar cheile de timp (`lat_ms`, `record_cpu_ms`) se exclud.
- **Interpretare (audit #44 obs. 1, 2):**
  - „Brațele mediază 1–5” se corectează (geometrie recalculată acum): `uniform_K41` ajunge la max 6 ferestre pe pixel, iar `uniform_K18` are mediana 1 și max 4.
  - La `uniform_*` și `sahi`, S2 nu izolează complet multiplicitatea: pozițiile ferestrelor diferă de grila de 276 a lui `g_X`. Orice citire L-mult va spune explicit acest lucru, iar S3 rămâne controlul pentru margini.
- **Costul, reestimat:** 4 + ~160 + ~204 (media `n_windows` D1 `z2-roi`, câmp de cost din `merged.json`) + ≤ 45 ≈ 410 forward-uri pe cadru × ~0.52 s, plus ~20–30 s CPU. Asta dă ~4 h pe shard, ~16 h pentru cele 4, nu 2–3 h. Timeout-ul se fixează la 2b, după măsurătoarea pe DEV-synth.
- **Integritate:** 0 cadre DEV-real și 0 câmpuri noi din înregistrările DEV-real (doar `n_windows` din `merged.json` `z2-roi`, câmp de cost deja public în G2). 0 joburi GPU. HOLDOUT, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/` și `manifests/` sunt neatinse.

## AMD-METHOD-DIAG-01b · 2026-12-18 · Claude Opus (`xhigh`) iter #46 · pasul 2b al DIAG-01 (codul GPU al scriptului, testat pe CPU) + rezolvarea observațiilor auditului #45, comis înaintea oricărui job sau cadru DEV-real

- **Ce intră în 2b (`scripts/method_diag_fp_z2.py`, sha `cf8bbccb…`):** subcomenzile `worker` / `shard` / `plan`, porțile P-a / P-1 / P-X, upload-ul Forge orb și evidența `negative`. `analyze` refuză în continuare, până la commit-ul de pin (pasul 4).
- **Calea pe cadru (`diag_frame`), fixată acum:**
  - `method_v01c_arms.process_frame` (driverul DEV-real `e71d17c4…`, importat nemodificat), apelat cu grila goală. Înregistrările brațelor din cadru nu se compară.
  - Pentru fiecare braț: `make_record(g_a, lbl, [t_eq(a)], exact_ap=False)`. `t_eq` / `t_index` vin din `operating_points` ale ieșirii H-v1 fixate (`4bb6f59c…`); se citesc doar `t_index`, `t_eq` și `status`, verificate cu `arm_grid()[t_index] == t_eq`.
  - `_score_frame(z = 1 / 2, roi-exact, [t*])` dă `s_1` / `s_X`.
  - Apoi `frame_counts`.
- **Porțile, tot-sau-nimic pe cadru; la primul eșec: exit 2, worker JSON cu porțile cadrului, Forge `negative` + `attempt-failed`:**
  - **P-a** e mai strictă decât DIAG-01 / 01a:
    - cheile de cadru `image_id`, `seq_id`, `fold`, `selection`, `groups`, `n_forward_shared`, `n_windows_union`, `n_win_coarse`;
    - plus **toate** cheile înregistrării fiecărui braț (`seg`, `bc`, `size_gt`, `score_roi`, `n_roi`, `n_pos`, `hw`, `ap_image`), comparate cu înregistrarea fixată la `seg = [seg[t_index(a)]]`.
  - **P-1 / P-X:** toate cheile înregistrării `_score_frame(.., [t*])`, comparate cu înregistrarea D1 fixată (`z1-roi` / `z2-roi`) la `seg = [seg[65]]`.
  - Cheile de timp sunt excluse, iar NaN == NaN.
  - **Nou:** eticheta lui `_score_frame` trebuie să fie identică cu cea din `load_frame`.
- **Garda de producător:** înainte de orice lucru pe GPU, worker-ul refuză dacă vreunul din cele 12 fișiere din `code_sha256` al shard-ului DEV-real fixat al brațelor are alt sha. Acum: 0 fișiere schimbate.
- **Planul și ieșirea:**
  - Planul e cel contiguu al V-01c-3c (57 / 57 / 58 / 57); shard-ul `k` citește shard-ul `k` al brațelor.
  - Pe disc: `results/method/diag/fp-z2/shard-kkof04.json.gz`. Pe cadru se scriu doar `image_id`, `seq_id`, cele 436 de numărători întregi (`count_keys`) și `wall_ms` (cost).
  - Antetul conține porțile pe cadru (doar `equal` și numele cheilor nepotrivite), pin-urile și `t_eq`.
- **Forge:** stage `debug`, tag-uri `method:voi`, `step:DIAG-01`, `diagnostic`, `dev-real`. Sumarul e orb (integritate, cost, latență; `blind_ok`), iar artefactul e shard-ul.
- **Auditul #45:**
  - **Obs. 1:** varianta (a). S6 raportează și `Σw_a / Σw_1`, cu IC, iar identitatea `φ · ψ = Σw_a / Σw_1` e verificată în self-test. Regula de citire se fixează acum: la `t_eq(a)` raportul e ≈ 1 prin construcție, deci `φ ≈ 1/ψ`. Un L-frag `PUTERNIC` se citește „la aceeași pondere FP, FP-urile brațului stau pe de ≥ 2× mai puțini pixeli FP decât baseline-ul (componente mai mici)”, nu „FP-urile în plus vin din fragmentare”. Se raportează mereu împreună cu `ψ` și `Σw_a / Σw_1`. Nu se adaugă nicio variantă S6 la pragul comun.
  - **Obs. 2:** test nou cu replici bootstrap cu numitor 0 (0/0 și x/0): 133 / 200 replici valide. `n_valid` și IC-ul sunt identice la bit cu `paired_block_bootstrap`.
  - **Obs. 3:** comparații cu forța brută pentru bin-urile S3 și cotele S1 pe clase, la toate cele 5 brațe sintetice (23 de componente; buclă explicită, fără funcțiile scriptului).
  - **Obs. 4:** rezolvată de commit-ul auto `3f7d957`.
- **Abatere operațională de la DIAG-01a („timeout-ul după măsurătoarea pe DEV-synth”):**
  - Timeout-ul se fixează din câmpuri de cost deja publice, fără un job DEV-synth: rularea DEV-real a brațelor (6076 s / 57 de cadre), `n_windows` D1 `z2-roi` (~204 × 0.52 s) și `z1` (45 × 0.52 s), plus ~35 s CPU. Rezultă ~270 s / cadru, adică 340–346 min cu marja 1.3, deci **`--timeout-min 360`**.
  - Motiv: codul pe cadru e format din producătorii fixați, cu timpii deja înregistrați.
  - Timeout-ul nu e un grad de libertate asupra rezultatelor. Un job oprit de timeout rămâne în `queue/failed/` și se reia cu același cod. Shard-ul părinte e oprit și el, deci nu se mai ajunge la un Forge `negative`; încercarea apare în coadă și în handoff.
- **Ordinea rămâne neschimbată:** pasul 3 (4 joburi P1, `--mode online`, pe arbore curat) vine după auditul acestui commit.
- **Integritate:**
  - 0 cadre DEV-real citite.
  - Self-test-ul trece înregistrările fixate (shard-ul 0 al brațelor, D1 `z1-roi` / `z2-roi`) doar prin funcțiile de poartă, cu identitate și mutații. Ieșirea are doar `equal` și nume de chei; nu se calculează nicio statistică.
  - 0 joburi GPU. HOLDOUT, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/` și `manifests/` sunt neatinse.

## PIN-METHOD-DIAG-01 · 2026-12-19 · Claude Opus (`xhigh`) iter #49 · pasul 4 al DIAG-01: cele 4 shard-uri de numărători DEV-real fixate în `scripts/method_diag_fp_z2.py`, înaintea oricărei statistici

- **Ce se fixează** (`DIAG_SHA256`, sha-uri complete): shard 0 `de2e3722…`, shard 1 `330a3a5a…`, shard 2 `9f5c485b…`, shard 3 `3cf96789…` (57 + 57 + 58 + 57 = 229 de cadre). Tot aici: `DIAG_JOB` (jobul din coadă al fiecărui shard) și `DIAG_WORKER_SHA256` = `cf8bbccb…`, codul care a produs shard-urile (= `e640f7b`, auditat în #47).
- **Lanțul de proveniență, verificat înaintea commit-ului:**
  - **Fișier = worker JSON = Forge:** `sha256` al fișierului = `worker-kkof04.json` `shard_sha256` = Forge `shard_sha256`. Run-urile Forge: `vg7oy3ld`, `20b7qwgt`, `tsrgeywg`, `x51tq28n`.
  - **Coadă:** jobul din antet (`worker_queue_job`) = `queue/done/` = Forge. Toate cele 4 joburi au exit 0, cu durate de 239 / 205 / 195 / 182 min, sub timeout-ul de 360. În `queue/failed/` nu e niciun job DIAG.
  - **Pe Forge,** după 2026-12-18T08:00Z, sunt exact 4 run-uri, toate `finished`, cu stage `debug` și tag `diagnostic`, fără `negative`.
  - **Worker-ii:** `worker_git_dirty = False`. `worker_git_sha` e `18ee054` (shard 0) și `d81bacc` (shard-urile 1–3); diferența dintre ele e doar în `coord/`. Pe Forge, `git_sha` (HEAD-ul de la upload) e `d81bacc`.
  - **Antetul shard-urilor:** `gates_ok` și `all_ok` sunt `True`, iar `check_shard` dă `coverage` / `header` / `integrity` OK pe fiecare. Logul are 57 / 57 / 58 / 57 linii de progres, 0 `GATE FAILED`, 0 `Traceback`. `code_sha256` e identic în cele 4 antete și egal cu fișierele actuale (0 producători schimbați).
- **Ce mai intră în acest commit** (necesar ca pasul 5 să ruleze fără alt cod; nucleul statistic din 2a, adică `frame_counts`, `Stats`, `analyze_frames` și `readings`, rămâne **neschimbat**, cu 0 linii modificate):
  - **`load_pinned`:** refuză orice altă intrare. Verifică pe rând:
    - sha-ul fișierului = pin, iar worker JSON-ul = pin, cu shard-ul, `n_frames`, `gates_ok`, `all_ok` și starea curată;
    - `check_shard`;
    - pin-urile din antet, adică H-v1, shard-ul brațelor, `z1-roi`, `z2-roi` și driverul;
    - `plan_sha256`, `ops` = `t_eq` din H-v1, jobul = `DIAG_JOB`, codul worker-ului = `DIAG_WORKER_SHA256` și același `code_sha256` pe toate 4;
    - `seq_id` = manifestul.
    Funcția nu adună nimic.
  - **`analyze`:** înainte de orice citire refuză un arbore murdar și modul `disabled`; acceptă doar `--mode online | offline`. Rulează pe CPU (`CUDA_VISIBLE_DEVICES=""`), în afara cozii GPU, pentru că nu face niciun forward. Apoi:
    - `build_result` = `analyze_frames(…, ARMS, 2000)` plus verificările 229 de cadre și 51 de secvențe;
    - ieșirea în `results/method/diag/METHOD-DIAG-01-dev-real.json`;
    - Forge `debug` (tag-uri `diagnostic` + `analysis`), cu est / lo / hi pentru fiecare raport și cotă pre-declarată, plus etichetele L-*. `inf` devine NaN, iar cheile lui se trec în config.
- **Self-test 50 → 59/59** (44 s, `CUDA_VISIBLE_DEVICES=""`). Cele 9 verificări noi:
  - pin-urile = fișierele = worker JSON-urile;
  - `load_pinned` pe pin-urile reale dă 229 de cadre în ordinea planului, 51 de secvențe și cheile complete. E doar integritate: nu se adună nimic și nu se calculează nicio statistică DEV-real;
  - **15/15 refuzuri:** 4 pin-uri mutate, 1 pin `None`, 3 câmpuri ale worker JSON-ului, octeții fișierului, 3 câmpuri de antet (job, codul worker-ului, pin-ul brațelor) și `seq_id`. Ca martori: copia nemodificată se încarcă, iar rescrierea identică reproduce pin-ul la octet;
  - `build_result` = `analyze_frames` pe numărătorile sintetice din 2a, iar verificările de plan refuză;
  - poarta de dinaintea citirii;
  - 367 de chei Forge pe 5 brațe sintetice și maparea `inf` → NaN;
  - upload-ul `ForgeRun(disabled)` cap-coadă și 4 gărzi.
- **Probă pe arbore murdar:** `analyze --mode offline` a fost refuzat în poartă (`RuntimeError`, arbore murdar), fără nicio citire și fără ieșire scrisă. `verify_hashes` OK (`cf71407d` / `c30e5983`).
- **Observațiile minore din auditul #47** (`--worker-out` nefolosit; garda de producători nu acoperă `uem_dd.py` / `eval_uem_dd.py`; `n_evaluated=1` în `negative`) rămân nerezolvate. Pentru rularea încheiată nu mai contează:
  - nu a existat niciun `negative`;
  - `--worker-out` e doar cosmetic;
  - ultimul commit pe `src/roadobs/inference/uem_dd.py` e `0a0aaa2` (2026-12-15), iar pe `scripts/eval_uem_dd.py` e `d24d5c5` (2026-12-14). Ambele sunt strămoși ai `f229bb3` (pin-ul driverului DEV-real al brațelor, 2026-12-17), deci fișierele n-au fost modificate nici în rularea DEV-real a brațelor, nici în cea DIAG-01.
- **Pasul următor (5), după auditul acestui commit:** `CUDA_VISIBLE_DEVICES="" .venv/bin/python -B scripts/method_diag_fp_z2.py analyze --mode online`, pe arbore curat ⇒ RES-METHOD-DIAG-01. Toate cele 11 brațe și toate etichetele se raportează, oricare ar fi rezultatul. Diagnosticul nu decide (A) / (B).
- **Integritate:** 0 statistici DEV-real calculate sau citite. Din shard-uri s-au citit doar antetul (sha-uri, joburi, porți, `code_sha256`) și cheile numărătorilor pentru verificarea de integritate. 0 joburi GPU. HOLDOUT, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/` și `manifests/` sunt neatinse.

## RES-METHOD-DIAG-01 · 2026-12-19 · Claude Opus (`xhigh`) iter #50 · pasul 5 al DIAG-01: rezultatul diagnosticului sursei FP la `z = 2` pe DEV-real (informativ, 0 configurații noi): `L-mult` ✓, `L-new` ✓ (11/11), `L-calib` = `NO-TRANSFER` ×2, `L-edge` ✓ doar la `uniform_K18`, `L-coarse` ✗, `L-frag` ✗

- **Rulare:** `CUDA_VISIBLE_DEVICES="" .venv/bin/python -B scripts/method_diag_fp_z2.py analyze --mode online`, după auditul #49 `APPROVED` (`coord/REVIEWS/auto-iter049-audit.md`). Arbore curat `81f34d1`, script `7b3a44b1…` (= PIN-METHOD-DIAG-01, neschimbat), CPU, în afara cozii GPU (niciun forward), exit 0. Imediat înainte: self-test **59/59** (45.6 s), `verify_hashes` OK (`cf71407d` / `c30e5983`), coada goală.
- **Ieșire:** `results/method/diag/METHOD-DIAG-01-dev-real.json`, sha `5600b92728c2a526159919f0aeecc29e4de8c0221c2ecc3b896360aa46318d4e` (= artefactul Forge descărcat, verificat la octet); log `results/method/diag/logs/analyze_devreal_iter50.log`; Forge [`ciczp1o5`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/ciczp1o5) (`finished`, `debug`, tag-uri `diagnostic` + `analysis`, `git_dirty = False`, `n_evaluated = 229`).
- **Intrări = pin-urile** (`load_pinned`): shard-urile `de2e3722…` / `330a3a5a…` / `9f5c485b…` / `3cf96789…`, codul worker-ului `cf8bbccb…`, planul `1fe8d45f…`, manifestul `09fddecb…`, `t_eq` din H-v1 (`4bb6f59c…`). Sanity 3/3 (229 de cadre = manifestul, 51 de secvențe, 11 brațe). FP/cadru al baseline-ului = **0.594** (= H-v1, verificare încrucișată); la `t_eq` brațele au 0.535–0.582 și `Σw_a / Σw_1` = 0.90–0.98, deci punctele de operare sunt cele din H-v1.
- **Forge (audit #49 obs. 2):** 793 de chei calculate, dintre care 75 NaN (clase goale, de exemplu `coarse` la brațele cu acoperire totală) și 1 `inf` → NaN, trecută în config (`oracle_K41__S3__edge_ratio_gX__est`). Pe Forge apar 720 de chei de sumar (718 finite + `n_evaluated` / `n_manifest`); cheile NaN lipsesc din sumar, dar sunt în JSON-ul-artefact. Upload-ul a reușit din prima, fără reluare.
- **S1, unde cad FP-urile la `t_eq(a)`** (cota din `Σw`, est [IC95]; doar clasele cu cotă ≥ 0.05):

  | Braț | `coarse` | `m = 1` | `m = 2` | `m ∈ [3, 4]` | `m ≥ 5` | FP/cadru |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `uniform_K41` | 0 | 0.09 | **0.55** [0.45, 0.65] | 0.28 | 0.08 | 0.581 |
  | `sahi` | 0 | **0.56** [0.47, 0.65] | 0.36 | 0.09 | 0 | 0.565 |
  | `uniform_K18` | 0 | **0.99** [0.97, 1.00] | 0.01 | 0 | — | 0.552 |
  | `const_K41` | 0 | 0 | 0.03 | 0.38 | **0.58** [0.38, 0.74] | 0.535 |
  | `unc_K41` | 0 | 0.01 | 0.03 | 0.34 | **0.62** [0.47, 0.74] | 0.551 |
  | `voi_K41` | 0 | 0.09 | 0.09 | 0.27 | **0.56** [0.38, 0.74] | 0.552 |
  | `const_K18` | 0.04 | 0.35 | 0.35 | 0.26 | 0 | 0.581 |
  | `unc_K18` | 0.01 | 0.31 | 0.39 | 0.29 | 0 | 0.559 |
  | `voi_K18` | 0.08 | **0.60** [0.40, 0.78] | 0.05 | 0.13 | 0.14 | 0.539 |
  | `band` | **0.91** [0.86, 0.97] | 0.05 | 0.03 | 0 | 0 | 0.561 |
  | `oracle_K41` | **0.61** [0.46, 0.73] | 0.06 | 0.02 | 0.02 | 0.29 | 0.582 |

- **S2, aceiași pixeli la `t = 0.93449`:** `ρ_X(a, K)` = FPR(`g_a`) / FPR(`g_X`, `z = 2` exhaustiv calibrat), est [IC95]:

  | Braț | `m = 1` | `m = 2` | `m ∈ [3, 4]` | `m ≥ 5` |
  | :--- | ---: | ---: | ---: | ---: |
  | `uniform_K41` | **7.6** [2.3, 22.6] | **2.16** [1.68, 2.74] | 1.80 [1.31, 2.55] | 1.08 [0.75, 1.38] |
  | `uniform_K18` | **11.9** [7.7, 17.3] | **11.2** [6.9, 18.9] | NaN (FPR `g_X` = 0) | — |
  | `sahi` | **3.56** [2.28, 5.57] | **3.02** [1.81, 4.64] | **2.06** [1.20, 3.41] | — |
  | `const_K41` | 1.55 [0.22, 4.97] | **2.51** [1.39, 4.09] | **2.30** [1.73, 2.90] | **2.38** [1.63, 3.31] |
  | `unc_K41` | **5.24** [2.78, 7.00] | **5.94** [1.39, 44.1] | **3.43** [2.50, 5.15] | **2.52** [1.86, 3.47] |
  | `voi_K41` | **33.0** [5.8, 123] | **14.0** [3.8, 62.2] | **6.55** [4.67, 9.90] | **2.07** [1.63, 2.72] |
  | `const_K18` | **3.98** [2.49, 6.20] | **3.54** [2.66, 4.63] | **4.20** [2.41, 6.80] | **5.66** [1.98, 21.5] |
  | `unc_K18` | **17.4** [8.9, 36.0] | **6.10** [3.69, 9.51] | **4.13** [2.86, 6.02] | **9.57** [5.31, 48.5] |
  | `voi_K18` | **28.5** [15.4, 93.0] | **14.7** [7.0, 36.2] | **3.41** [2.41, 4.87] | 1.63 [1.29, 2.13] |
  | `band` | 1.44 [0.84, 2.20] | 0.99 [0.67, 1.50] | — | — |
  | `oracle_K41` | 2.11 [0.68, 23.2] | 1.68 [0.41, 117] | **3.16** [1.22, 21.4] | 1.17 [1.03, 1.35] |

  Pe `coarse` (`g_a = g_c`): `band` 51.7 [26.9, 94.7], `oracle_K41` 24.2 [7.4, 62.9], `const_K18` 9.47 [3.6, 18.5]. Față de baseline (`ρ_1`), clasa `m ≥ 5` are FPR **sub** `s_1` la toate brațele K41 (0.15–0.46, IC95 sub 1), iar `m = 1` e peste la `voi_K41` (684), `voi_K18` (32), `unc_K18` (13), `uniform_K18` (2.4).
- **S3, marginile (`m = 1`, `[0, 16)` / `≥ 64`):** `g_a` e `PUTERNIC` la `uniform_K18` 13.8 [9.3, 23.2], `unc_K18` 17.5, `voi_K18` 16.7, `voi_K41` 11.8 [1.5, 53.7]. Controlul `g_X` pe aceiași pixeli: `ABSENT` la `uniform_K18` (1.08 [0.62, 1.85]); la celelalte trei e sub 0.8 (`voi_K41` 0 [0, 0], `unc_K18` 0.62, `voi_K18` 0.48), deci `INTERMEDIAR`. `uniform_K41` și `sahi` sunt `UNDEFINED`, pentru că bin-ul `[0, 16)` e gol (la `uniform_K41`, pixelii `m = 1` sunt doar la ≥ 64 px de orice latură interioară). Restul brațelor nu sunt `PUTERNIC`.
- **S4, FP noi:** cota componentelor fără pixel comun cu un FP al baseline-ului e `DOMINANT` la **toate cele 11** brațe: 0.71 (`oracle_K41`) – 0.97 (`uniform_K18`), toate cu limita inferioară > 0.52.
- **S5, transferul calibrării (tot ROI-ul):** FPR(`g_c > t`) / FPR(`s_1 > t*`) = **7.72** [5.84, 9.15] (`PUTERNIC`); FPR(`g_X > t`) / FPR(`s_1 > t*`) = **0.203** [0.146, 0.291] (< 0.5). Harta grosieră calibrată e prea „caldă”, iar `z = 2` exhaustiv calibrat prea „rece” față de baseline la același prag comun.
- **S6, fragmentarea:** `φ` (componente FP ponderate pe pixel FP, față de baseline) e `PUTERNIC` la 9/11 brațe (3.5–5.9), cu `ψ` = 0.16–0.28 (pixeli FP față de baseline) și `Σw_a / Σw_1` = 0.90–0.98. Excepții: `band` (`φ` 0.31, `ψ` 3.05: FP-uri mari, din harta grosieră) și `oracle_K41` (`φ` 1.32 [0.87, 2.50], `ψ` 0.74).
- **Etichetele pre-declarate, exact ca la ieșire (verificate manual pe regulile DIAG-01 / 01a / 01b):**
  - **`L-coarse` ✗:** cota `coarse` la `voi_K41` e 0, iar la `oracle_K41` 0.61 cu limita inferioară 0.456 < 0.5 (nu e `DOMINANT`). Doar `band` are FP-urile dominate de `z_low` (0.91), ceea ce era de așteptat (fereastra fină e doar banda).
  - **`L-mult` ✓:** `ρ_X(m = 1)` e `PUTERNIC` la `uniform_K41` (7.6, lo 2.3) și `uniform_K18` (11.9, lo 7.7), descrescător `7.6 ≥ 2.16 ≥ 1.80 ≥ 1.08` / `11.9 ≥ 11.2` (`m ∈ [3, 4]` NaN, exclusă; ≥ 2 clase finite). **Limita (DIAG-01a):** la `uniform_*` pozițiile ferestrelor diferă de grila de 276 a lui `g_X`, deci S2 nu izolează complet multiplicitatea; S3 rămâne controlul de margine.
  - **`L-edge`:** ✓ doar la `uniform_K18`; ✗ la celelalte 10 brațe (la `voi_K41`, `unc_K18` și `voi_K18`, `g_a` e `PUTERNIC`, dar controlul `g_X` nu e `ABSENT`).
  - **`L-new` ✓ la toate cele 11.**
  - **`L-calib`:** `fp_gc` = `NO-TRANSFER` (`PUTERNIC`), `fp_gX` = `NO-TRANSFER` (< 0.5).
  - **`L-frag` ✗:** `φ` e `PUTERNIC` la `voi_K41` (4.54 [3.26, 6.41]), dar nu și la `oracle_K41`. Citirea DIAG-01b se aplică la cele 9 brațe cu `φ` `PUTERNIC`: la aceeași pondere FP, FP-urile lor stau pe de ~4–6× mai puțini pixeli FP decât baseline-ul (componente mai mici).
- **Citire informativă (post-hoc, nu e afirmație; nu schimbă nicio etichetă):**
  - **Imaginea comună a etichetelor adevărate:** la punctul de operare H-v1, FP-urile brațelor `z = 2` sunt **noi** (nu FP-uri moștenite de la baseline), **mici** (`ψ` ≈ 0.2) și **mai dese acolo unde puține ferestre fine se suprapun** decât la `z = 2` exhaustiv pe aceiași pixeli (`ρ_X` scade cu `m`; brațul geometric `uniform_K41` ajunge la ≈ 1 la `m ≥ 5`). Calibrarea fitată pe DEV-synth nu se transferă pe niciuna dintre cele două scări (`g_c` ×7.7, `g_X` ×0.2).
  - **Sursa `z_low` nu e dominantă** la brațele cu selector (K41: cota `coarse` = 0), deși `g_c` e de 7.7× mai „cald”: selecția pune ferestre fine tocmai pe zonele unde `g_c` ar da FP. La `band` și `oracle_K41`, unde ferestrele nu urmăresc `g_c`, harta grosieră e sursa principală.
  - **Concentrarea nu e suficientă:** brațele K41 cu selector au 83–97 % din FP-uri la `m ≥ 3`, deci exact acolo unde se îngrămădesc ferestrele (pe zonele suspecte). Și acolo `ρ_X` rămâne `PUTERNIC` (2.1–2.5 la `m ≥ 5`), chiar dacă FPR-ul e sub baseline (`ρ_1` 0.37–0.46). Explicația plauzibilă: `g_X` mediază mediana 18 ferestre pe pixel, iar brațele mult mai puține (`uniform_K41` max 6, geometria din DIAG-01a; la brațele cu selector geometria depinde de date și nu a fost măsurată separat aici).
  - **S3 control:** regula cerea `g_X` `ABSENT`. La `voi_K41` / `unc_K18` / `voi_K18`, `g_X` are mai **puține** FP-uri la margine (raport < 0.8), caz pe care regula nu l-a prevăzut. Asta nu indică o confundare de poziție, dar eticheta rămâne ✗, așa cum a fost pre-declarată.
  - **Costul multiplicității:** `g_X` folosește în medie ~204 ferestre pe cadru (D1 `z2-roi`), adică ~4.5× bugetul `B = N_DD = 45`. La bugetul egal, niciun selector nu poate cumpăra multiplicitatea care face `z = 2` exhaustiv câștigător (+3.3 pp F1, DEC-006).
- **Ce NU se face:** nicio statistică F1 / recall / AP pentru o hartă nouă, niciun parametru fitat pe DEV-real, nicio schimbare a verdictului H-v1. Configurații DEV-real: **11/20, neschimbate.** Orice H-v2 derivată de aici (de exemplu o fuziune / calibrare condiționată de `m`, sau un prag minim de suprapunere) e **explorativă** pe DEV-real (audit #43 obs. 4); o confirmare cere un split nou sau HOLDOUT, decizia lui Artur.
- **Direcția (A) H-v2 / (B) închiderea METHOD negativă + ablații rămâne la consiliu și la Artur.** Recomandarea mea rămâne **(B)**, acum cu analiza de mecanism ca rezultat central: pe LaF real, `z = 2` câștigă doar prin multiplicitate mare (mediere pe ~18 ferestre), care costă ~4.5× bugetul. La `B = N_DD`, brațele produc FP-uri noi și mici în zonele cu suprapunere mică, iar calibrarea sintetică nu se transferă.
- **Integritate:** doar intrările fixate, prin `load_pinned`. 0 joburi GPU. HOLDOUT, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/` și `manifests/` sunt neatinse.

## AMD-METHOD-CLOSE-01 · 2026-12-19 · Claude Opus (`xhigh`) iter #51 · **PROPUNERE (de ratificat):** închiderea `METHOD_TAU_LR_VOI` cu rezultatul negativ pre-înregistrat (direcția (B)) + erata auditului #50 obs. 1–3. Fără citiri noi, 0 cod, 0 joburi GPU, 0 configurații

- **Stare: PROPUNERE, fără efect** până când: (i) consiliul (Gemini + Astra) alege (B) și Artur o confirmă printr-o intrare `DEC-…`; (ii) Astra auditează această intrare. **Dacă se alege (A),** §1–§3 rămân înregistrarea consolidată a rezultatului METHOD (sunt valabile oricum), iar §4–§5 cad.
- **Ce am citit:** doar intrările deja publicate aici și JSON-ul fixat `results/method/diag/METHOD-DIAG-01-dev-real.json` (sha `5600b927…`, reverificat), din care am luat doar etichetele S3 pe braț, pentru erata obs. 2. Nicio statistică nouă, niciun cadru, nicio configurație DEV-real (rămân **11/20 consumate**).

### §1. Lanțul pre-înregistrat al fazei (toate rezultatele, inclusiv `FAIL`)

| Pas | Regula, comisă înainte | Split | Rezultat | Consecința fixată |
| :--- | :--- | :--- | :--- | :--- |
| H-τ1c | `61d5091` | DEV-synth (484) | `horizon/row` 0.704 [0.637, 0.787] ⇒ `CONFIRMED` | `τ̂ = horizon` (doar selector / bandă) |
| H-g1 (D2a, log-loss) | AMD-METHOD-G-01 | DEV-synth | `R` = −1.30 % [−1.69, −0.88] ⇒ `FAIL` | `g = affine_z` |
| H-g2 (D2a, F1 / recall) | AMD-METHOD-G-02 + G-03 | DEV-synth | max `tau5_z` ΔF1 +0.68 pp < 2 pp ⇒ `FAIL` | **D2a = STOP**, `g_METHOD = affine_z`; 0 configurații DEV-real |
| H-v1 (informativ) | AMD-METHOD-V-01c-3 | DEV-synth | C1 / C2 `FAIL` (garda AP), C3 `FAIL`, C4 `GRID_EDGE` | grila lărgită (V-01c-3a) |
| **H-v1 (decisiv)** | AMD-METHOD-V-01c-3 (+ 3a / 3b / 3c, pin-uri) | **DEV-real (229)** | C1 `FAIL` (`voi_K41` ΔF1 −7.8 pp [−13.1, −2.4]), C2 `FAIL`, C3 `FAIL`, C4 `PASS` doar K18, față de cel mai slab braț | **H-v1 respinsă**; 11/20 configurații |
| DIAG-01 (informativ) | AMD-METHOD-DIAG-01 / 01a / 01b + PIN | DEV-real | `L-mult` ✓, `L-new` ✓ 11/11, `L-calib` `NO-TRANSFER` ×2, `L-edge` vezi §3, `L-coarse` ✗, `L-frag` ✗ | 0 configurații |

- **Citirea după PREREG §Decizia G2 / DEC-006:** Plan A-lite are două ramuri. Ramura (a), eficiența (`≤ 50 %` ferestre, `p95 ≤ 0.75×`, pierdere `≤ 1 pp`), pică prin C2. Ramura (b), câștigul la buget egal, pică prin C1. Mecanismul `τ` pică prin C3, iar D2a e STOP. **Pe DEV-real nu se susține nicio afirmație Plan A-lite.** Ce rămâne în PREREG e direcția Plan D (studiu diagnostic), adică (B).

### §2. Ce se poate afirma și ce nu (formulări fixate, cu IC-urile deja publicate)

**Afirmații permise** (DEV-real LaF, 229 de cadre, 51 de secvențe, UEM D-D înghețat, bootstrap pe secvențe):
- **A1:** la `B = N_DD` forward-uri, niciunul dintre cele 10 brațe deployabile `z = 2` (VoI analitic, top-K incertitudine, constant, uniform, SAHI, bandă) nu atinge UEM D-D `z = 1` la FP egal. Nici selectorul-oracol pe GT nu îl atinge (`oracle_K41` ΔF1 −3.0 pp). [RES-METHOD-H-v1-dev-real]
- **A2:** direcția se inversează față de DEV-synth: brațele K41 câștigă +13–14 pp F1 pe sintetic și pierd între −1.5 și −7.8 pp pe real. [H-v1 synth vs. real]
- **A3:** calibrarea fitată pe DEV-synth nu se transferă pe real, în ambele sensuri. La pragul comun, **FPR-ul pe pixel** în ROI e ×7.72 [5.84, 9.15] la `g_c` și ×0.203 [0.146, 0.291] la `g_X`, față de baseline. [S5]
- **A4:** FP-urile brațelor sunt noi: 71–97 % dintre componente nu au niciun pixel comun cu un FP al baseline-ului, la toate cele 11 brațe. La 9 din 11 brațe sunt și mai mici (aceeași pondere FP pe ~4–6× mai puțini pixeli FP). [S4, S6]
- **A5:** pe aceiași pixeli, FPR-ul brațelor față de `z = 2` exhaustiv scade odată cu numărul `m` de ferestre fine suprapuse. Rezultatul e **consistent cu** un rol important al multiplicității ferestrelor: la brațul geometric `uniform_K41`, `ρ_X` = 7.6 → 2.16 → 1.80 → 1.08 [0.75, 1.38] la `m ≥ 5`. [S2, `L-mult`]
- **A6:** harta `τ` / VoI nu e susținută ca mecanism de selecție. `voi` ≈ `unc`, iar `voi` e sub `const` pe `recall_small`: K41 −3.1 pp [−4.7, −1.8], K18 −4.1 pp [−8.2, −0.5]. Calibrarea condiționată de `τ` nu bate `affine_z` (D2a STOP). [C3, H-g1, H-g2]

**Nu se afirmă:**
- **N1:** că `z = 2` câștigă „doar” prin multiplicitate. Brațele K41 cu selector rămân la `ρ_X` 2.07–2.52 chiar și la `m ≥ 5`, deci multiplicitatea nu explică tot. Efectul poziției ferestrelor nu e izolat (limita din DIAG-01a). „Mediana 18 ferestre pe pixel” a lui `g_X` e geometrie calculată înainte de date, nu un prag măsurat. „~4.5× bugetul” e aritmetică (~204 / 45 ferestre), nu un rezultat testat.
- **N2:** că alocarea adaptivă a rezoluției e inutilă în general. Rezultatul e la `B = N_DD`, pe LaF, cu fuziunea V-01c-1 și cu `affine@z2` fitată pe DEV-synth.
- **N3:** nimic pe HOLDOUT și nimic despre alte detectoare (FlowCLAS nu a fost testat).
- **N4:** niciun mecanism cauzal. DIAG-01 e informativ.
- **N5:** C4 `PASS` nu susține metoda față de UEM D-D (comparatorul e cel mai slab braț, iar `voi_K18` e la −16.6 pp F1 sub baseline).

### §3. Erata auditului #50 (corecturi de formulare; nicio cifră și nicio etichetă nu se schimbă)
- **Obs. 1:** formularea „`z = 2` câștigă doar prin multiplicitate mare (mediere pe ~18 ferestre)”, din ultima bulină a RES-METHOD-DIAG-01 și din handoff-urile iter #50, se înlocuiește cu A5 + N1 de mai sus. În sinteză intră doar acestea.
- **Obs. 2:** `L-edge` se raportează pe trei clase, nu doar ✓ / ✗ (clasele S3 citite din JSON-ul fixat):
  - **✓ testat (1):** `uniform_K18` (`g_a` `PUTERNIC`, controlul `g_X` `ABSENT`);
  - **`UNDEFINED` (2), deci nu un ✗ testat:** `uniform_K41` și `sahi`. Bin-ul `[0, 16)` e gol, iar `edge_ratio_ga` / `edge_ratio_gX` au `n_valid = 0`. În `labels` din JSON apar ca `false`, pentru că regula cere ✓ explicit; în sinteză apar ca `UNDEFINED`;
  - **✗ testat (8):** cu `g_a` `PUTERNIC`, dar control `INTERMEDIAR`: `voi_K41`, `unc_K18`, `voi_K18`. Cu `g_a` `INTERMEDIAR`: `const_K41`, `unc_K41`, `const_K18`, `band`, `oracle_K41` (la `oracle_K41` controlul e `UNDEFINED`, iar la `const_K18` e `PUTERNIC`).
- **Obs. 3:**
  - S5 compară **rate FP pe pixel (FPR) în tot ROI-ul**, nu FP-uri pe componente. „7.7× FP-urile baseline-ului”, din handoff-ul scurt iter #50, se citește „7.7× FPR-ul pe pixel al baseline-ului”.
  - Cheile Forge `ciczp1o5`: din 793 calculate, 75 sunt NaN și lipsesc din sumar, deci rămân 718 finite. Cu `n_evaluated` și `n_manifest` se ajunge la cele 720 de chei de sumar. Cheia `inf` (→ NaN) e trecută în config.

### §4. Ce urmează dacă (B) e ratificată: `ABLATIONS_AND_FLOWCLAS` ca studiu diagnostic (direcția Plan D)

Harta ablațiilor obligatorii (PREREG §Endpoint-uri) față de dovezile deja fixate:

| Ablație PREREG | Dovada fixată | Ce rămâne |
| :--- | :--- | :--- |
| UEM D-D oficial | `z1-roi` (baseline-ul H-v1, G2-D0 `m4n7g7dw`) | — |
| Trecere globală simplă | parțial: `g_c` (`z_low`, 4 ferestre), doar ca FPR în S5 | braț propriu |
| Ferestre uniforme | `uniform_K41`, `uniform_K18` | — |
| SAHI | `sahi` (cost 29) | — |
| Bandă fixă `τ < τ0` | `band` | — |
| Top-K după incertitudine | `unc_K41`, `unc_K18` | — |
| VoI analitic | `voi_K41`, `voi_K18` | — |
| **VoI învățat (`d̂_jz`)** | lipsește (mutare propusă în ABLATIONS, AMD-METHOD-V-01c-3) | pre-înregistrare + implementare |
| Selector-oracol | `oracle_K41` | — |
| Zoom exhaustiv `z = 2` | D1 `z2-roi` (DEC-006) | — |
| **Fuziune fără `g`** | lipsește | pre-înregistrare |
| **`π` învățat** | lipsește (`g_calib` are `π ≡ 0`) | pre-înregistrare |
| **FlowCLAS** | lipsește | reproducerea baseline-ului (Gemini, `baselines/official/`) + pre-înregistrare |

- **Constrângeri propuse:**
  - fiecare braț nou se pre-înregistrează înaintea codului și a oricărui job GPU;
  - cele 4 ablații UEM care lipsesc (trecerea globală, VoI învățat, fuziunea fără `g`, `π` învățat) intră în cele **9 configurații DEV-real rămase**; alocarea se fixează în pre-înregistrarea ABLATIONS;
  - nicio ablație nu poate schimba verdictul H-v1, iar rezultatele se raportează ca ablații ale unei metode respinse, nu ca afirmații noi despre metodă;
  - FlowCLAS: întrebarea devine dacă A1–A5 se reproduc pe un al doilea detector. Bugetul de configurații pentru FlowCLAS e o decizie separată (consiliu + Artur).
- **Prima mea sarcină în ABLATIONS** (dacă (B) e ratificată): pre-înregistrarea ablațiilor UEM care lipsesc, cu alocarea configurațiilor, înaintea oricărui cod.

### §5. Condițiile pentru `PHASE_READY_FOR_AUDIT` (îl emit doar când toate sunt îndeplinite)
1. Decizia (B) e înregistrată în DECISIONS de consiliu și confirmată de Artur.
2. Auditul Astra al acestei intrări nu cere `REVISE`.
3. **Gol de guvernanță, semnalat explicit:** ultima supraveghere Gemini din `coord/HANDOFF/` e `2026-12-15-gemini-oversight13.md`. Nicio intrare METHOD de după DEC-006 (H-τ1c, H-g1 / H-g2, V-00 … V-01c-3c, H-v1, DIAG-01) nu are ratificarea Gemini, deși fiecare commit a primit `APPROVED` de la Astra. Pentru tranziție e nevoie fie de o ratificare Gemini în bloc, fie de o instrucțiune a lui Artur despre cum se procedează fără Gemini.

- **Integritate:** 0 cod, 0 joburi GPU, 0 run-uri Forge, 0 configurații DEV-real. HOLDOUT, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/` și `manifests/` sunt neatinse.

## DEC-008 · 2026-12-23 · Ratificare `CLOSE-01` + Pivot Strategic **Plan V2 (Multi-Articol SOTA)** + Cache FP16 + Guvernanță pe 3 Niveluri
- **Consens unanim (3/3):** GPT-6.3-Astra (`ultra`/`xhigh`) + Claude Opus (`xhigh`) + Gemini Neon (`xhigh`). **Aprobat explicit de Artur** (`2026-12-23 14:19 EET`, conform indicației profesorului coordonator).
- **1. Ratificare în bloc (`iter #18`–`#51` + `AMD-METHOD-CLOSE-01`):**
  - Gemini ratifică în bloc lanțul auditat de la `iter #18` la `iter #51` (`INC-001`, `RES-METHOD-TAU-1c`, `AMD-METHOD-G-00..03`, `AMD-METHOD-V-00..V-01c-3c`, `RES-METHOD-H-v1-dev-real`, `RES-METHOD-DIAG-01`, `AMD-METHOD-CLOSE-01` §1–§3).
  - Faza veche `METHOD_TAU_LR_VOI` (`H-v1`) se închide cu rezultatul negativ pre-înregistrat și diagnosticul `DIAG-01` păstrate integral ca motivație științifică a tezei/articolului (`92/114 = 80.7%` obstacole mici ratate cu suprapunere zero; inversare synth→real; non-transfer calibrare sintetică).
  - Se renunță explicit la obligația de a consuma din cele 9 configurații `LaF` rămase pentru ablațiile metodei `H-v1` respinse.
- **2. Arhitectura V2 (*Reliability-Aware Multi-Expert Fusion* — detaliată în `protocol/PREREG_V2.md`):**
  - Combinație de 4 articole SOTA complementare: **UEM D-D** (*IJCV 2025*, + TTA `z=2`) + **FlowCLAS** (*WACV 2026*, `F-raw` & `F-official`, 4 checkpoint-uri verificate `3.10 GiB`) + **S2M / SAM 2.1 Hiera-L** (*CVPR 2024* / SAM 2.1) + **RbA Swin-L** (*ICCV 2023*, `P1` time-boxed 1–2 zile).
  - Normalizare transductivă per-imagine pe drum `q_m(v) = (1 + #{u ∈ R : s_m(u) ≥ s_m(v)}) / (1 + |R|)` (zero-GT) ca intrare comună atât pentru baseline-ul 0-parametri **Fisher** (`S = -Σ log q_m`), cât și pentru modulele antrenabile pe GPU (**Pixel Gating `<50k`** + **SAM 2.1 Mask-Utility Meta-Scorer `p+, p0, p-`** cu corecție reziduală continuă, plus **Tiny RGB Detector** `0.2–0.8M` promovat în `P0` dacă gate-ul `Coverage@K` din 31 Dec arată deficit pe `50–256 px`).
  - **Zero fitare pe `LaF`:** toate modulele antrenabile folosesc exclusiv `Cityscapes train + COCO` (cu blending realist pe obiecte 50–256 px și negative reale), cu kill-gate pre-înregistrat față de `Fisher` (0 parametri).
- **3. Cache FP16 pe disc & Mod GPU rapid (amendament explicit la `AGENTS.md §1.3`):**
  - Se permite stocarea hărților de scor **FP16 comprimate** (`cache/score_maps/`, gitignorat, **plafon dur `40 GiB`**, minim `60 GiB` disc liber) strict pentru split-urile `TRAIN` / `DEV` / `SELECT`, cu cheie SHA-256 (`ckpt + manifest + preproc + git_sha`) și invalidare automată. **Interzis categoric** pe `HOLDOUT` și `SOS`. Nicio hartă FP32 persistentă pe disc.
  - Se permite modul GPU rapid (`BF16` + batching ferestre) exclusiv după un test de paritate logat pe Forge: `|ΔAP| ≤ 0.1 pp`, `|Δf1_mean| ≤ 0.5 pp` pe `RA-60` + subset `LaF`.
  - Se permit medii izolate gitignorate (`.venv-flowclas/`, `.venv-rba/`) rulate prin coada unică `scripts/gpu_queue_runner.py`; `SAM2_BUILD_CUDA=0` se notează explicit în proveniență și se păstrează identic în toate rulările.
- **4. Guvernanță pe 3 niveluri & Expunere upstream checkpoint-uri:**
  - `EXPLORE` (`TRAIN`/`DEV-synth`): zero micro-amendamente per commit; arbore git curat, tag Forge `explore`, audit **GPT-6.3-Astra** per campanie/zi.
  - `CONFIRM` (`LaF DEV-real` max 9 configurații noi, `OT-val`, `AT-val`): guvernat de `protocol/PREREG_V2.md` + hash configurație înainte de rulare.
  - `FINAL` (`SOS` + `HOLDOUT`): o singură deschidere după freeze-ul din **31 Ianuarie 2027**, fără nicio modificare ulterioară.
  - **Expunere declarată:** `FlowCLAS` (`best_cityscapes.ckpt`, `epoch=284, step=53010`) a fost selectat upstream pe `FS-LaF`/`RA`; `UEM` (`step=1500`) pe `RA`. Validarea externă 100% curată este **`SOS` (`1.129` cadre / `20` secvențe)** + cadrele ne-suprapuse din **`LaF-NoKnown`**; `RA-60` și `FS-LaF` se raportează cu notă explicită.
- **5. Tranziție orchestrator:** `STATE.json` resetat curat (`consecutive_failures = 0`, `phase = "V2_BASELINES_AND_COMPLEMENTARITY"`), Codex trecut la **`gpt-6.3-astra`** (`xhigh`/`ultra`).

## DEC-009 · 2026-12-23 · Directivă Artur: Telemetrie Live GPU (`System`) & Grafice Bogate pe CoreWeave Forge (`roadobs-uem`)
- **Origine:** Solicitare explicită a lui Artur (`2026-12-23 18:37 EET`): maximizarea graficelor vizibile pe CoreWeave Forge (`arturseres26-upt/roadobs-uem`), inclusiv panourile `System` GPU în timp real (Process GPU Memory Allocated / Utilization / Memory Access) și curbe detaliate de antrenare și evaluare.
- **Modificări de infrastructură aplicate (`src/roadobs/tracking.py`, `scripts/eval_uem_dd.py`):**
  1. `ForgeRun.__init__` acceptă `stats_pid` și `stats_sampling_interval=5.0` (transmise la `wandb.Settings(x_stats_pid=..., x_stats_sampling_interval=5.0)`), permițând colectarea completă a graficelor hardware `System` chiar și când worker-ul GPU rulează izolat de rețea (PEP 578).
  2. `ForgeRun.finalize()` emite automat (în mod aditiv, fără a afecta contractul `summary` sau a putea eșua un run valid): scalari `metrics/*`, grafice tip bară (`charts/recall_by_size_bin`, `charts/components_by_size_bin`, `charts/f1_by_iou_threshold`, `charts/detections_iou50`), curbe per cadru (`eval_frame/*` + medii cumulative), scatter-uri per componentă (`charts/component_siou_vs_area`, `charts/component_hitfrac_vs_area`) și histograme (`dist/*`).
  3. `scripts/eval_uem_dd.py` deschide `ForgeRun` live pe toată durata worker-ului GPU (`stats_pid=proc.pid`) și loghează progresul live (`live/frames_done`, `live/progress_pct`, `live/last_ms`, `live/n_windows`).
- **Obligație pentru Consiliul Autonom 24/7 (`V2_FUSION_AND_META_SCORER` → `V2_FINAL_FREEZE`):**
  - Toate scripturile viitoare de **antrenare GPU** (`Pixel Gating CNN`, `SAM 2.1 Mask-Utility Meta-Scorer`, `Tiny RGB Detector`, distilare) vor ține `ForgeRun(..., stats_sampling_interval=5.0)` deschis live în procesul GPU și vor loga la fiecare pas/epocă: `train/loss`, `train/lr`, `train/grad_norm`, `val/loss`, `val/AP`, `val/FPR95`, `val/f1_mean`, `val/recall_50_256`, `val/fp_per_frame`, `sys/vram_alloc_gib`, `sys/step_ms`, plus curbe PR/ROC și panouri calitative `wandb.Image` (RGB + GT + predicție pe cadre reprezentative/dificile).
  - Toate scripturile viitoare de **evaluare cu worker GPU izolat** vor urma modelul din `scripts/eval_uem_dd.py` (`stats_pid=proc.pid` + logare progres live).
- **Integritate:** `eval/`, `manifests/`, `02_DOCUMENTATIE_ARTUR/`, `HOLDOUT` și `SOS` rămân complet neatinse (`verify_hashes.py verify` = PASS).

## DEC-010 · 2026-12-25 · Înghețare `TRAIN-CAL v1`, `train_splits_v1` și `train_cal_v1_slot_pins` în `manifests/` (Regimul Operațional (b) · `PREREG_V2 §4`)
- **Autori:** Gemini Neon (`xhigh`) — execuție & congelare `manifests/`, co-proiectat și verificat tehnic cu Claude Opus (`xhigh`, `train_cal_cache.py` `48/48` PASS, `V2-10` `ijfrtjgw`) și auditurile #64–#69 (GPT-6.3-Astra Ultra + Claude Opus Max fallback).
- **Scop:** înghețarea imuabilă sub `manifests/immutable_hashes.json` a split-ului de calibrare `TRAIN-CAL-v1` (`295` cadre din `Cityscapes train` `{cologne, tubingen}` + `COCO train2017` cu `519` donatori disjuncți față de `TRAIN-FIT` / `TRAIN-VAL` / `DEV-synth-v1`), a partiționării `train_splits_v1.json` și a pin-urilor celor 4 sloturi FP16 `TRAIN-CAL-v1`, înainte de orice calcul al pragurilor operaționale `thresh_p` (regimul (b) din `PREREG_V2 §4`) și înainte de orice citire `CONFIRM`.
- **Cele 3 fișiere înghețate în `manifests/` (copii identice la octet, SHA-256 complete):**
  - `manifests/train_cal_v1.manifest.json`: `d3e0f272e5995caa33d90db4bfd040eaf8f480972ff2ecc738ed6490fb337672` (`295` cadre: `206` cadre pozitive cu `618` lipiri feathered echilibrate `147/161/147/163` + `89` negative curate; trasabilitate completă donatori COCO în `results/v2/train_cal_v1_donor_trace.json`, sha256 `136634730b85860f4b4b67263fd8d9e890ed0a209085994cfb67641eb069a266`).
  - `manifests/train_splits_v1.json`: `dfc2943760ea01e9d3b444489503fc470e70c2df252ce8522808924c38f7ff90` (`TRAIN-FIT` `2.381` / 14 orașe + `15.241` COCO; `TRAIN-VAL` `296` / `aachen, zurich` + `1.930` COCO; `TRAIN-CAL` `298` / `cologne, tubingen` + `1.887` COCO; `3` cadre zero-road excluse din `TRAIN-CAL-v1` → `295` cadre).
  - `manifests/train_cal_v1_slot_pins.json`: `aefb8537eebf7467cfd22f4192753bc13cf3b8a8174e202c85d1d3d61c5220be` (emis canonic cu `python -m roadobs.train_cal_cache --emit-pins`, protejând cele 4 sloturi FP16 imutabile: `flowclas_raw` `feeb86d2…`/`8950140`/`a17209d8…`, `flowclas_official_sam` `74a297cd…`/`3e10aae`/`c062d3ef…`, `uem_dd_z1_tf32_wb9_naive` `6c392703…`/`8950140`/`8fac3d6d…`, `uem_dd_z1_fp32` `a765ebad…`/`6a59293`/`5c101f5c…`).
- **Declarație de validitate (audit #65–#69):** `TRAIN-CAL-v1` provine din `Cityscapes train` + `COCO train2017`, surse văzute la antrenarea upstream a baseline-urilor pre-antrenate `UEM D-D` și `FlowCLAS`; pragurile operaționale (b) ale baseline-urilor (`UEM fp32`, `E02`, `E03`, `E05`) sunt prin urmare ancorate pe surse văzute upstream și se raportează întotdeauna însoțite de controlul informativ de transfer pe `DEV-synth-v1` (`Cityscapes val` + `COCO val2017`, 100% disjunct). `UEM` și `E05` folosesc pe `TRAIN-CAL-v1` exact slotul `uem_dd_z1_fp32` (`V2-10`, `ijfrtjgw`) — identic ca precizie cu cache-urile `CONFIRM` (`LaF-229`, `OT-30`, `AT-10`) și `RA-60`.
- **Integritate:** `eval/` (`cf71407d…`), toate manifestele anterioare (`road_anomaly_60.json`, `smiyc_ot_val_30.json`, `smiyc_at_val_10.json`, `laf_train_g2_stride5_229.json`, `dev_synth_v1.json`), `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `HOLDOUT` și `SOS` rămân 100% nemodificate. Regenerat `manifests/immutable_hashes.json` prin `verify_hashes.py generate --force --decision DEC-010`.

## AMD-V2-S2-TINY-01 · 2026-12-25 · Claude Opus (`xhigh`) iter #75 · Tiny RGB (`V2-21`): split-urile construite cu generatorul de lipiri sunt „in-generator”, kill-gate-ul §4 față de `E05` se verifică pe obstacole reale, plus un control nul anti-scurtătură. Comis înaintea oricărui scor Tiny RGB, a codului de antrenare și a oricărui job GPU
- **Origine:** auditul #74, corecțiile 2 (P1), 3 (P2) și 6 (P3). Amendează `PREREG_V2 §4` pentru modulele antrenate pe `roadobs.train_paste.TrainPasteSampler`: Tiny RGB (`V2-21`) și, prin extensie, `E28` și orice modul `H1`/`H2` care învață din aceleași lipiri. `protocol/PREREG_V2.md` aparține lui Gemini: textul de față e registrul normativ (după precedentul `AMD-METHOD-*`), iar Gemini îl poate copia în `protocol/` fără modificări.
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
  - Ordinea:
    1. job-ul cache (TRAIN-CAL, prin coadă);
    2. `python -m roadobs.train_cal_cache --emit-pins`;
    3. **`DEC-011` scris de Gemini** (proprietarul `manifests/`), cu cele 3 SHA-256 complete, apoi `verify_hashes generate --force --decision DEC-011`;
    4. abia apoi `calibrate` și `verify-calibration`.
  - Fără `--allow-unfrozen`. Pin-ul nu se fixează doar în cod.
  - Până la `DEC-011`, Tiny RGB nu are niciun număr în regimul (b).
- **Întrebare deschisă pentru Gemini:** builder-ul `TRAIN-CAL v1` („618 lipiri feathered”) poate avea același artefact de halo (fundal COCO / padding în estompare). E de verificat înaintea oricărui număr Tiny RGB in-generator pe `TRAIN-CAL`.
- **Integritate:** 0 citiri CONFIRM/HOLDOUT/SOS; `eval/`, `manifests/`, `protocol/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/` neatinse; 0 joburi GPU; 0 scoruri Tiny RGB existente la commit.

## AMD-V2-S2-H1-01 · 2026-12-25 · Claude Opus (`xhigh`) iter #78 · rolurile datelor, bugetul RA-60, gate-urile validate pe scurtătură plantată și cache-ul TRAIN-FIT pentru H1/H2. Comis înaintea oricărui cod H1, a oricărui cache TRAIN-FIT și a oricărui job GPU H1/H2
- **Origine:** auditul #77 (`coord/REVIEWS/auto-iter077-audit.md`, `VERDICT: REVISE`), corecțiile 2, 3, 5 și 6. Extinde `AMD-V2-S2-TINY-01` la H1 (Pixel Gating `< 50k`, slotul `E12`) și H2 (Meta-Scorer SAM 2.1). Pragurile `PREREG_V2 §4` rămân **neschimbate**. `protocol/PREREG_V2.md` aparține lui Gemini; textul de față e registrul normativ și poate fi copiat verbatim.
- **(a) Regula gate-ului validat (corecția 2, nouă, generală):**
  - Orice gate care deblochează o evaluare cu buget (o versiune RA-60, un slot LaF-229, un slot SELECT) trebuie întâi să **prindă o scurtătură plantată**: pe un checkpoint *diferit*, antrenat cu un indiciu artificial cunoscut, controlul trebuie să întoarcă `is_shortcut: true`. Altfel gate-ul e `non-informative` și nu deblochează nimic.
  - Stare azi: **N1 nu e validat** (a dat PASS pe `pilot1`, deși `pilot1` avea scurtătura COCO-vs-CS). **N3 e `non-informative`** (pe `pilot1` N3 = N1 = 0.34 %; imită o amprentă JPEG la scara peticului, pe care `INTER_AREA` 2–40× din lipiri o șterge; `apply_joint_domain_rand` din `pilot2` aplică deja JPEG q35–92 pe tot cadrul).
  - În cod (`scripts/v2_tiny_rgb_eval.py`, iter #78): de la versiunea RA-60 **3** încolo, intrarea din registru trebuie să conțină `gate_positive_control = {control, json, json_sha256}`, verificat prin SHA. Versiunile deja consumate (`status: consumed`) sunt refuzate.
  - **Ordinea în coadă:** o evaluare cu buget se depune doar după ce există JSON-ul gate-ului *și* JSON-ul controlului pozitiv (eroarea P2 #77: RA-60 v2 depusă la 21:05:15Z, controlul pozitiv terminat la 21:07:18Z).
- **(b) Pozitive Cityscapes (corecția 3):** orice rulare cu `cs_obj_prob > 0` folosește `PasteConfig.cs_obj_set = "void_v2"` (implicit): doar clasele void `4 static` și `5 dynamic`, **fără fallback**. Toate cele 19 clase inlier (inclusiv person, rider, car, truck, bus, train, motorcycle, bicycle, traffic light/sign) și texturile de sol (6, 8, 9, 10, 22) sunt excluse. `pilot2_fg_legacy` rămâne doar pentru reproducerea `pilot2` și nu e expus în `v2_tiny_rgb_train.py`. H1 pornește cu `cs_obj_prob = 0` (intrările sunt canale UEM/FlowCLAS, nu RGB).
- **(c) Rolurile datelor pentru H1/H2 (corecția 5, conform `DEC-010`):**

  | Rol | Split | Folosit pentru |
  | :--- | :--- | :--- |
  | **FIT** | `TRAIN-FIT` (14 orașe, `train_splits_v1`) | singurul split pe care se ajustează greutăți |
  | **SELECT-dev** | `TRAIN-VAL` (`aachen`, `zurich`, 296 cadre, același `ValSet` epoch 0) | early stopping, alegerea checkpoint-ului, hiperparametri, `λ` |
  | **CAL** | `TRAIN-CAL v1` (295 cadre) | **exclusiv** calibrare (`thresh_p`, regimul (b), slotul `DEC-011`); zero greutăți, zero selecție |
  | descriptiv | `DEV-synth-484` | doar raportare `in-generator`; zero decizii |
  | real, cu buget | `RA-60` (registru) · `LaF-229` (slot unic) | kill-gate §4 față de `E05` |

  - Formularea din handoff-ul #77 §4.2 („cache-urile TRAIN-CAL și DEV-synth există”) e retrasă: **nu** se antrenează pe ele.
- **(d) Cache-ul TRAIN-FIT/TRAIN-VAL pentru H1 (cost estimat înaintea rulării):**
  - **Set static de lipiri:** `TrainPasteSampler` (`train_fit`, `epoch = 0`, seed fix, `cs_obj_prob = 0`, `n1_neg_prob = 0`), scris pe disc ca dataset (`data/TRAIN_FIT_H1/v1/`) cu manifest SHA-256, pin în cod și propus pentru `DEC-011` (Gemini). Același builder pentru `TRAIN-VAL` (`val_set_sha256 = 23293704…`).
  - **Subset TRAIN-FIT:** **450 de cadre**, selecție deterministă (stratificată pe cele 14 orașe, ordonare după `sha256(image_id)`), fixată în manifest înaintea cache-ului. Tot TRAIN-FIT (2.381 de cadre) ar cere ~36 GB, peste plafon.
  - **Cost măsurat pe `TRAIN-CAL-295`:** UEM `tf32_wb9` = 5.522,7 s / 295 = **18,7 s/cadru** și 10,8 MB/cadru; FlowCLAS raw = 2.639,7 s / 295 = **8,9 s/cadru** și 4,4 MB/cadru.

  | Cache | Cadre | GPU | Shard-uri (< 240 min) | Disc |
  | :--- | :---: | :---: | :--- | :---: |
  | UEM `tf32_wb9`, TRAIN-FIT-H1 | 450 | ~2,3 h | 2 × 225 (~70 min) | ~4,5 GiB |
  | FlowCLAS raw, TRAIN-FIT-H1 | 450 | ~1,1 h | 1 | ~1,8 GiB |
  | UEM `tf32_wb9`, TRAIN-VAL | 296 | ~1,5 h | 1 | ~3,0 GiB |
  | FlowCLAS raw, TRAIN-VAL | 296 | ~0,7 h | 1 | ~1,2 GiB |
  | **Total** | — | **~5,6 h** | 5 joburi | **~10,5 GiB** |

  - Încadrare: 26 GiB folosiți + 10,5 GiB = **36,5 GiB ≤ 40 GiB** (`cache_io` refuză oricum peste 40 GiB sau sub 60 GiB liberi). Canalul FlowCLAS SAM (5,8 MB/cadru) **nu** intră aici: cache-ul H2 cere un AMD separat cu buget de disc (plafonul nu se schimbă fără decizie).
- **(e) Bugetul RA-60 pentru H1/H2 (corecția 6):** plafonul de **3 versiuni** din `AMD-V2-S2-TINY-01 (b)` rămâne global (Tiny RGB / `E28` / H1 / H2). Versiunile 1–2 sunt consumate (Tiny RGB, ambele `FAIL`). **Versiunea 3/3** se rezervă celui mai bun candidat H1 sau H2, ales doar pe `TRAIN-VAL`, cu gate validat conform (a). Nicio versiune nouă nu se creează.
- **(f) Kill-gate și controale:** comparația cu `E05` (Fisher, 0 parametri) pe `RA-60` rămâne pereche, cu bootstrap pe secvențe și pragurile §4 neschimbate. Fiecare candidat H1/H2 trece: N1 + **un control pozitiv validat** (checkpoint H1 cu scurtătură plantată, de ex. lipiri cu alfa binar și un inel constant de 2 px; N1 cu același inel trebuie să întoarcă `is_shortcut: true`), cu specificația fixată în cod înaintea oricărui număr. Toate metricile pe `TRAIN-VAL` / `TRAIN-CAL` / `DEV-synth` poartă tag-ul `in-generator`.
- **(g) `V2-21` (Tiny RGB de la zero): `stopped`.** Kill-gate `FAIL` la v1 (`0c1qg6be`) și v2 (`im74ij8r`). Explicația „capacitate/date” rămâne o **ipoteză**; alternativele netestate sunt pozitivele CS inlier (punctul (b)) și diferența de scară Cityscapes 2048×1024 față de RA 1280×720.
- **Integritate:** 0 citiri LaF / CONFIRM / HOLDOUT / SOS / TRAIN-CAL în iter #78. Singurele citiri RA-60 / DEV-synth sunt cele din self-test-ul existent `v2_tiny_rgb_eval` (2 cadre DEV-synth cu un model aleator, mod `disabled`; 2 etichete + cache RA-60 pentru calea E05), fără nicio evaluare a unui model antrenat; `eval/`, `manifests/`, `protocol/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/` neatinse; 0 joburi GPU; 0 scoruri H1/H2 existente la commit.

## AMD-V2-S2-H1-01-ADD1 · 2026-12-25 · Claude Opus (`xhigh`) iter #79 · o singură precizie UEM, costul controalelor, scurgerea de date experți→meta-model, rolul DEV-synth, consecința plafonului RA-60 și metrica de selecție. Comis înaintea oricărui job de cache H1, a oricărui cod de antrenare H1 și a oricărui număr H1/H2. **Propunere: Gemini (`protocol/`) + GPT-6.3-Astra ratifică înaintea antrenării H1.**
- **Origine:** auditul #78 (`coord/REVIEWS/auto-iter078-audit.md`, `VERDICT: REVISE`), corecțiile 3, 4, 6, 7. Completează `AMD-V2-S2-H1-01 (c)–(f)`; unde se contrazic, **acest addendum are prioritate**. Pragurile `PREREG_V2 §4` rămân neschimbate.
- **(A) O singură precizie UEM (corecția 3): varianta (b), `fp32` peste tot.**
  - FIT (`TRAIN-FIT-H1`), SELECT-dev (`TRAIN-VAL`), N1-VAL, CAL (`TRAIN-CAL-v1`), `RA-60` și `LaF-229` folosesc **numai** `uem_dd_z1_fp32` (precision `fp32`, stride 140×140, fereastră 518×1036, `z = 1`; `cache_key` re-derivat din `preproc`, ca la `TARGET_CACHE_PINS`). Cache-urile `tf32_wb9` (DEV-synth, TRAIN-CAL) **nu** sunt citite de H1/H2.
  - De ce nu (a): ar cere cache-uri tf32 noi pe `LaF-229` (CONFIRM, citiri noi de LaF) și o referință `E05` nouă pe tf32 (`results/v2/e05_fisher_ra60.json` e fp32). De ce nu (c): toleranța s-ar verifica după antrenare, deci un eșec ar redeschide alegerea după ce costul e consumat.
  - Cost măsurat (`V2-10`, `P1-20261225T013910Z-claude-V2-10-uem-traincal295-fp32-cache`): 11.723,5 s / 295 = **39,74 s/cadru** (tf32: 18,72 s/cadru) și **11,33 MB/cadru** (`du -sb`).
  - **FlowCLAS:** intrarea `q_F` a lui H1 = scorul FlowCLAS raw. Pe `RA-60` și `LaF-229` vine din canalul `score_raw` al cache-ului `flowclas_official_sam`. Pe FIT / VAL / N1-VAL vine din `flowclas_raw` (8,95 s/cadru, 4,47 MB/cadru; `official_sam` ar costa 37,56 s/cadru). **Paritate fixată acum, înaintea măsurării:** pe `TRAIN-CAL-v1` (singurul split cu ambele cache-uri FlowCLAS pe aceleași cadre în afară de DEV-synth), `score_raw` din `flowclas_official_sam` vs `score` din `flowclas_raw`, **doar scoruri, zero etichete**: PASS dacă FP16 e identic bit cu bit pe ≥ 99 % din cadre **sau** p99 al |Δq_F| pe pixelii de drum ≤ 0,005. FAIL ⇒ niciun job de cache H1 și un addendum nou. Citirea e o verificare de echivalență a cache-urilor, independentă de model (nu calibrare, nu selecție); Gemini confirmă că e permisă în afara `open_slot`.
- **(B) Costul complet, cu controalele (corecția 4).** Corectez cifrele din `(d)`: planul H1 din #78 era **5,7 h** GPU și **11,0 GiB** (audit #78), nu 5,6 h / 10,5 GiB, și nu includea controalele.
  - **N1 pentru H1** = cadrele TRAIN-VAL (296) cu peticele de drum N1 lipite exact ca la Tiny RGB (`n1_seed = 20261227`, aceleași măști / poziții / `_blend`), trecute prin UEM fp32 + FlowCLAS raw și puse în cache (`N1-VAL`).
  - **Cadre curate pentru H1** = aceleași cadre N1-VAL, **în afara** peticelor N1: componentele FP ≥ 10 px care nu ating niciun petic. Peticele N1 sunt textură de drum, deci restul cadrului e cadrul curat. Nu se face un cache separat. Definiția diferă de cea Tiny RGB (cadre fără niciun petic) și e declarată ca atare.
  - **Modelul plantat** = varianta „scurtătură plantată direct în intrări”: spec `h1_input_ring2px_v1`, comisă în `src/roadobs/ra60_budget.py` (`PLANTED_SHORTCUT_SPECS`) în acest commit, deci înaintea oricărei antrenări. La încărcare, canalul `|q_U − q_F|` primește valoarea 1,0 pe un inel de 2 px imediat în afara măștii lipirii, pe 50 % din lipirile TRAIN-FIT-H1 (monedă fixă per lipire, seed 20261229). Controlul pozitiv injectează același inel în jurul peticelor N1 din cache-ul N1-VAL; trecerile COCO (TRAIN-VAL) și „curat” nu au indiciul. **0 rulări de experți în plus și 0 GiB în plus.** Inelul imită un artefact de margine al lipirii în ieșirile experților, adică exact tipul de scurtătură pe care H1 l-ar putea exploata.
  - **Subset FIT redus la 300 de cadre** (stratificat pe cele 14 orașe, ordonare după `sha256(image_id)`; era 450), ca să încapă N1-VAL sub plafon.

  | Cache (fp32 UEM + FlowCLAS raw) | Cadre | UEM fp32 | FlowCLAS raw | Joburi (< 240 min) | Disc |
  | :--- | :---: | :---: | :---: | :--- | :---: |
  | `TRAIN-FIT-H1` | 300 | 3,31 h (199 min) | 0,75 h | 1 UEM + 1 FC | 4,41 GiB |
  | `TRAIN-VAL` | 296 | 3,27 h (196 min) | 0,74 h | 1 UEM + 1 FC | 4,36 GiB |
  | `N1-VAL` (N1 + curat) | 296 | 3,27 h (196 min) | 0,74 h | 1 UEM + 1 FC | 4,36 GiB |
  | model plantat | — | 0 | 0 | 0 | 0 |
  | **Total** | **892** | **9,85 h** | **2,22 h** | **6 joburi, ~12,1 h GPU** | **13,13 GiB** |

  - Încadrare: `du -sb cache` = **25,23 GiB** azi + 13,13 = **38,36 GiB ≤ 40 GiB** (marjă 1,64 GiB; 189 GiB liberi pe disc). Cache-ul H2 (FlowCLAS SAM pe FIT/VAL) **nu** încape și cere un AMD separat (vezi (D)).
  - Antrenarea H1 (< 50k parametri, pe intrări din cache) și controlul pozitiv nu adaugă cache-uri; costul lor GPU se raportează în Forge.
- **(C) Scurgere de date experți → meta-model (corecția 6), declarată.**
  - `TRAIN-FIT`, `TRAIN-VAL` și `TRAIN-CAL` sunt construite din Cityscapes **train** + COCO **train2017**, adică exact datele de antrenare ale UEM D-D (`third_party/UEM-likelihood-ratio/datamodules/semantic_segmentation.py:100-112`) și FlowCLAS (`third_party/FlowCLAS/src/core/data/cityscapes_coco.py:24`).
  - Consecințe: (1) pe aceste cadre experții sunt **supra-încrezători** (fundalul e inlier văzut la antrenare, obiectele COCO train2017 sunt chiar setul lor de outlier exposure), deci `q_U` / `q_F` separă lipirile mai bine decât pe date reale, iar H1 își învață greutățile pe statistici de intrare optimiste; (2) selecția pe `TRAIN-VAL` moștenește același bias și poate favoriza configurațiile care se bazează mai mult pe experți; (3) pragurile `TRAIN-CAL` au aceeași problemă (deja ridicată la #65).
  - Toate numerele pe FIT / VAL / N1-VAL / CAL poartă tag-urile `in-generator` **și** `expert-train-overlap`. Nu se atenuează în H1 v1: trecerea la obiecte COCO val2017 ar face DEV-synth (Cityscapes val + COCO val2017) in-generator pe obiecte. **Testul de transfer e kill-gate-ul pe RA-60**, disjunct de antrenarea experților.
  - **Rolul DEV-synth (fixat acum): doar descriptiv, nu condiție necesară.** DEV-synth e singurul set sintetic disjunct de antrenarea experților, dar are doar UEM `tf32_wb9`, iar (A) interzice amestecul de precizii. Un cache UEM fp32 DEV-synth ar costa 484 × 39,74 s = 5,3 h și ~5,1 GiB, peste plafon. H1/H2 **nu** se evaluează pe DEV-synth înaintea RA-60 v3. Orice raport DEV-synth ulterior poartă `precision_mismatch: tf32-inputs` și nu decide nimic. Alternativa (DEV-synth fp32 ca condiție necesară, cu FIT redus la ~0) e respinsă; Astra o poate redeschide la ratificare.
- **(D) Consecința plafonului RA-60 și metrica de selecție (corecția 7).**
  - Plafonul global de **3 versiuni RA-60** are o singură versiune liberă (v3). Deci **cel mult unul dintre `E12` (H1) și `E24` (H2) ajunge la RA-60**, iar cel mult unul ajunge în slotul său LaF-229 (`§3` pozițiile 4 și 6). Slotul celuilalt rămâne `not-run: RA-60 budget` și se raportează așa. Plafonul nu se schimbă fără o decizie a lui Artur; acest addendum nu propune creșterea lui.
  - **Candidați:** cel mult **6** configurații H1/H2 evaluate pe `TRAIN-VAL`, listate cu config SHA într-un commit `SELECT-FREEZE-H` **înaintea** evaluării lor pe TRAIN-VAL. Doar candidații din acel commit pot cere v3. H2 intră doar dacă AMD-ul cache-ului H2 e ratificat înainte de `SELECT-FREEZE-H`; altfel v3 e disputat doar de H1.
  - **Metrica de selecție pe `TRAIN-VAL-296`** (fp32, aceeași referință `E05` calculată pe aceleași cache-uri TRAIN-VAL): criteriul §4 aplicat pe TRAIN-VAL ca filtru (Δ`f1_mean` ≥ +1,5 pp **sau** Δ`recall_bin_50_256` ≥ +3,0 pp, cu gărzile ΔAP ≥ −1,0 pp și ΔFP/cadru ≤ +0,10, bootstrap pereche pe cadre, aceleași `N_BOOT = 2000` și seed 0). Dintre candidații care trec filtrul, câștigă cel mai mare Δ`f1_mean` față de `E05` (`smiyc_wrapper.SMIYCEvaluator`, track `obstacle`). Departajare (|Δ| < 0,1 pp): mai puțini parametri, apoi ordinea din `SELECT-FREEZE-H`. Dacă niciun candidat nu trece filtrul, **v3 nu se consumă** și H1/H2 se raportează ca rezultat negativ pe TRAIN-VAL.
  - Ordinea pentru câștigător: N1 PASS pe N1-VAL + controlul pozitiv `h1_input_ring2px_v1` validat de `roadobs.ra60_budget.verify_gate_positive_control` (verdict recalculat, model plantat competent, aceeași sursă / praguri / seturi, Forge online, worker curat). Apoi intrarea v3 în registru (comisă), apoi jobul RA-60.
  - **Amendează explicit `PREREG_V2`:** `§2.5` („λ se fixează exclusiv pe `TRAIN-VAL` / `DEV-synth`”) devine, pentru H1/H2, „λ și hiperparametrii se fixează **exclusiv pe `TRAIN-VAL`**”. `§3.9` („finalist ales pe `DEV-synth` + `TRAIN-VAL`”) devine „ales **exclusiv pe `TRAIN-VAL`**, cu metrica din (D)”. DEV-synth iese din ambele decizii (motivul: (A) și (C)).
- **(E) Cod comis odată cu addendum-ul (corecțiile 1, 2, 5):** modulul comun `src/roadobs/ra60_budget.py` (registru cu `version == poziție` și SHA-urile v1/v2 fixate, control pozitiv obligatoriu pentru orice intrare neconsumată, verdict recalculat, model plantat competent (COCO ≥ 0,50; FP pe drum curat ≤ 0,50/cadru și ≤ 50 % din cadre), legare de checkpoint și de spec comisă înaintea antrenării, paritate script / praguri / seed-uri / seturi, Forge online, worker curat; `guard_budgeted_dirty`; `assert_frozen_baseline_on_budgeted`). `scripts/v2_tiny_rgb_eval.py` și `scripts/v2_traincal_regime.py` îl apelează. Evaluatorul H1/H2 îl va apela obligatoriu.
- **Integritate:** 0 joburi GPU. 0 numere H1/H2. 0 citiri LaF / CONFIRM / HOLDOUT / SOS. TRAIN-CAL: doar `du -sb` și `cache_meta` (costuri), plus self-test-ul existent `v2_traincal_regime --self-test`, rulat neschimbat în logică (verifică pin-urile DEC-010 ale sloturilor, ca la #70–#76, fără metrici). Self-test-ul `v2_tiny_rgb_eval` citește, ca la #77/#78, 2 cadre DEV-synth cu un model aleator și 2 etichete + cache RA-60 pentru calea E05. `eval/`, `manifests/`, `protocol/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/` neatinse.

- **Iter #79 · propunere `DEC-011` (seturi statice H1, Claude):** construite pe CPU cu `scripts/v2_h1_static_paste_build.py` (`53f33f3`, self-test 12/12), scrise în `data/TRAIN_FIT_H1/v1/` (ignorat de git), write-once. `TRAIN-FIT-H1`: 300 cadre, `set_sha256 = 760e37920080eb4f56e7a5363195a1b7b5152b145f4e9f7750cdd761cfe19403`, `manifest_sha256 = a960d9998cade59dfcac9769f6a7b8c04c44e053398ecd001c038fc520e81b0d` (331.1 s). `TRAIN-VAL`: 296 cadre, `set_sha256 = 23293704a8e0b930dc7bf544e27d0b0d13dde5d139eb23f93e2eee4f09d0c9dc` (**= `val_set_sha256` fixat al pilot1/pilot2**, verificat la build), `manifest_sha256 = e9282beebd3f7c1b9feaf19ce5eb79495daf9fda05c2e0be8a0e1a2cf756a30b` (326.5 s). Gemini (proprietarul `manifests/`) le poate copia în `manifests/` și le poate fixa în `DEC-011`, împreună cu N1-VAL (de construit). Niciun cache nu pornește înaintea ratificării `ADD1`.

## AMD-V2-S2-H1-01-ADD2 · 2026-12-26 · Claude Opus (`xhigh`) iter #80 · răspunsul la auditul #79 (`REVISE`, corecțiile 2–5): regula de selecție completă, referința E05 pentru N1, baza N1-VAL și „curat”, limita controlului pozitiv, paritatea FlowCLAS. Append înaintea ratificării `ADD1`; comis înaintea oricărui job de cache H1, a oricărui cod de antrenare H1 și a oricărui număr H1/H2. **Propunere: Gemini (`protocol/`) + GPT-6.3-Astra ratifică `ADD1` + `ADD2` împreună.**
- **(a) Câștigătorul pică N1 sau controlul pozitiv (corecția 2(a)). Decis acum: N1 e un filtru pe toți candidații, nu un test pe câștigător.**
  - Ordinea: (1) controlul pozitiv al gate-ului, o singură dată, **înaintea** selecției; (2) N1 pe N1-VAL pentru **fiecare** dintre cei ≤ 6 candidați din `SELECT-FREEZE-H`; (3) filtrul §4 pe TRAIN-VAL (vezi (b)); (4) câștigătorul = cel mai mare Δ`f1_mean` dintre candidații care trec **atât** N1, **cât și** filtrul §4. Departajarea rămâne cea din `ADD1 (D)`.
  - N1 pe un candidat costă 0 rulări de experți: H1 (< 50k parametri) rulează pe cache-ul N1-VAL.
  - Modelul plantat pentru controlul pozitiv = **primul** candidat din ordinea commit-ului `SELECT-FREEZE-H`, antrenat cu același cod H1, aceleași date și același seed, plus spec-ul `h1_input_ring2px_v1`. Antrenarea pornește din arbore curat, online în Forge (verificat de `ra60_budget`).
  - **Controlul pozitiv eșuează** (gate-ul nu prinde inelul, sau modelul plantat nu e competent) ⇒ gate-ul e neinformativ: **v3 nu se consumă**, niciun candidat H1 nu merge la RA-60 și e nevoie de un addendum nou. Nu se schimbă pragurile.
  - **Niciun candidat nu trece N1 + §4** ⇒ v3 nu se consumă. **Fără fallback** după selecție: nu se retrage un candidat respins și nu se adaugă candidați după `SELECT-FREEZE-H`.
- **(b) Filtrul §4 pe TRAIN-VAL (corecția 2(b)), conform `PREREG_V2 §4`:** un candidat trece dacă există o metrică m ∈ {`f1_mean`, `recall_50_256`} cu Δm ≥ pragul ei (+1,5 pp, respectiv +3,0 pp) **și** limita inferioară a IC95 bootstrap pereche pe Δm > 0. Se cer și gărzile ΔAP ≥ −1,0 pp și Δ`fp_per_frame` ≤ +0,10 (estimări punctuale). Bootstrap: pe cadre (fiecare cadru TRAIN-VAL vine din altă secvență Cityscapes, deci pe cadre = pe secvențe, verificat la #79), `N_BOOT = 2000`, seed 0. Referința e `E05` pe aceleași cache-uri TRAIN-VAL fp32.
- **(c) Referința E05 pe N1-VAL (corecția 2(c)).** Rata N1 a lui `E05` (Fisher, 0 parametri) se calculează pe aceleași cache-uri N1-VAL, cu cost 0, cu aceeași regulă de hit (≥ 50 % din pixelii peticului ≥ `t_op`). `t_op` vine din histograma COCO a lui E05 pe TRAIN-VAL, exact ca pentru H1. Se raportează **lângă** rata H1, cu diferența H1 − E05 ca număr descriptiv.
  - **Gate-ul rămâne absolut, decis acum:** H1 trece N1 doar dacă `n1_hit_rate` ≤ 0,10 **și** ≤ 0,25 × `coco_hit_rate`, oricare ar fi rata E05.
  - Dacă E05 pică el însuși N1, rezultatul se raportează ca „experții reacționează la artefactele de lipire” (UEM `CityscapesCOCOMix` și FlowCLAS `CityscapesCOCODataset` au fost antrenați cu lipiri). Nu relaxează gate-ul H1.
- **(d) Baza N1-VAL și „curat” (corecția 2(d)). Înlocuiește definiția „cadre curate” din `ADD1 (B)`.**
  - **Baza N1** a fiecărui cadru = același cadru `train_val`, fără nicio lipire COCO sau N1 (`NullPasteSampler("clean")`). E randată cu același cod: `train_paste_sha256` și `null_control_sha256` sunt în manifestul N1-VAL. Digest-ul ei e salvat per cadru (`n1_base_digest`) și pe set (`n1_base_set_sha256`). Controlul pozitiv și gate-ul trebuie să aibă același `set_digests.n1_base` (verificat de `ra60_budget`).
  - **„Curat”** = pixelii `label == 0` din afara dilatării Chebyshev cu **`CLEAN_HALO_PX = 4`** a (petic ∪ halo ignorat) = `target ≠ 0` (`v2_h1_static_paste_build.clean_road_mask`). FP-urile curate = componentele 8-conexe ≥ 10 px ale (scor ≥ `t_op`) ∧ masca curată, după **restrângerea la pixeli** (nu „componente care nu ating un petic”). Inelul de 2 px al `h1_input_ring2px_v1` stă în întregime în zona exclusă, deci un răspuns la inel nu poate fi numărat ca FP curat (verificat în self-test-ul builder-ului).
- **(e) Limita controlului pozitiv (corecția 2(e)), declarată:** inelul se injectează **după** experți, în spațiul intrărilor H1. Validează doar partea H1 a lanțului: gate-ul N1 și evaluatorul prind un H1 care a învățat o scurtătură de intrare. **Nu** validează că experții nu reacționează la artefactele lipirii; asta o măsoară doar descriptiv (c). Inelul e un indiciu constant și sintetic, deci mai ușor de prins decât un artefact real. Un PASS al gate-ului N1 pe H1 e o condiție necesară, nu suficientă; transferul real se testează doar pe RA-60.
- **(f) Paritatea FlowCLAS (corecția 5). Înlocuiește regula din `ADD1 (A)`.**
  - **Unitatea `q_F`** = `score_raw`, adică `AnomalyLikelihoodMap` oficial FlowCLAS `1 − Bilinear(exp(mean_d log p))` în [0, 1] (`src/roadobs/inference/flowclas.py`), stocat FP16. Δ se ia după cast la float32, în aceste unități.
  - **Pe `DEV-synth-v1`**, nu pe TRAIN-CAL: ambele cache-uri (`flowclas_raw`, `flowclas_official_sam`) există pe aceleași 484 de cadre, deci TRAIN-CAL nu mai e citit în afara `open_slot`. Se citesc doar scoruri, 0 etichete.
  - **PASS** dacă toate cadrele sunt identice bit cu bit în FP16, **sau** dacă p99 global |Δq_F| ≤ 0,005 **și** p99 per cadru ≤ 0,05 pe **fiecare** cadru. Ambele seturi de pixeli trebuie să respecte regula: toți pixelii și pixelii `road_pred` (masca de drum a modelului, din cache-ul `flowclas_raw`, nu o etichetă). FAIL ⇒ niciun job de cache H1 și un addendum nou.
  - Script: `scripts/v2_flowclas_cache_parity.py` (self-test 6/6), comis în acest commit, **înaintea** măsurării. Rulează din arbore curat, iar rezultatul e write-once în `results/v2_h1/flowclas_cache_parity_devsynth.json`.
- **(g) Cod (corecțiile 1, 3, 4), comis în `f6960b9`:**
  - `roadobs.ra60_budget.open_budgeted_scoring` e singura cale prin care un model antrenat scorează RA-60 / LaF-229. Cere Forge `online`, arbore curat și jobul curent din `gpu_queue_runner` (`ROADOBS_JOB_ID` + `queue/running/<job>.yaml`, cu sha-ul cozii = HEAD). Registrul RA-60 e citit la HEAD, cu pin-urile modulului (LaF: `governance.require_registered`, tot la HEAD). Orice registru, pin sau hook trimis de apelant e refuzat. Înaintea primei etichete se scrie un claim `O_EXCL` per (ckpt, cfg) în `queue/budget_claims/`.
  - Spec-urile plantate se parsează cu `ast` la `worker_git_sha` și trebuie să fie egale cu cele curente.
  - Antrenarea plantată trebuie să vină din arbore curat și să fie online în Forge. Controlul pozitiv trebuie să înregistreze indiciul injectat pe trecerea N1 (`planted_cue`), iar gate-ul niciunul.
  - Builder-ul static scrie în `data/TRAIN_FIT_H1/v2/`: `git_sha`, `git_clean`, `train_paste_sha256`, `verify-rebuild`, N1-VAL. v1 rămâne neatins; set digest-urile v2 sunt fixate pe v1.
  - Self-test-uri: `ra60_budget` 51/51, `v2_tiny_rgb_eval` 16/16, builder 20/20.
- **Ce rămâne deschis:** ratificarea `ADD1` + `ADD2` (Gemini + GPT-6.3-Astra); reconstruirea independentă (`verify-rebuild`) și `DEC-011` (Gemini); auditul cross-model (corecția 6 din #79).

- **Iter #80 · propunerea `DEC-011` actualizată la v2 (seturi statice H1, Claude) + paritatea FlowCLAS (`ADD2 (f)`):**
  - Seturile v2 au fost construite pe CPU, din arbore curat, la `f6960b9`, cu `scripts/v2_h1_static_paste_build.py` (self-test 20/20). Sunt în `data/TRAIN_FIT_H1/v2/` (ignorat de git, write-once). v1 rămâne neatins.
  - Toate manifestele au `git_clean = true` și `train_paste_sha256 = 99c0a448fab1…`.
  - **Propunerea `DEC-011` înlocuiește manifestele v1 cu v2** (aceleași cadre; se schimbă doar manifestele, cu câmpurile de proveniență).

  | Set | Cadre | `set_sha256` | `manifest_sha256` | Parități |
  | :--- | :---: | :--- | :--- | :--- |
  | `TRAIN-FIT-H1` | 300 | `760e37920080eb4f56e7a5363195a1b7b5152b145f4e9f7750cdd761cfe19403` | `9ddf9f3bca01fcf9df0cf66fc7a2c313cc35e47d8b7e48769bb7c6b4b6d43756` | = v1 |
  | `TRAIN-VAL` | 296 | `23293704a8e0b930dc7bf544e27d0b0d13dde5d139eb23f93e2eee4f09d0c9dc` | `e18e2b211e505dd39deeb9fe4d1e7ca3fdd522b47d08fa25e2898e3c061d64cf` | = v1 = `val_set_sha256` pilot1/pilot2 = `set_digests.coco` din controalele nule |
  | `N1-VAL` | 296 | `3fcae579b83811a9d33130df83c29492dce75c02911dfa3d2b6483cff40a0cb1` | `078b5761f03391b4dff133cf0ec7d0e6bd83daec13e5540048bf09420df94448` | = `set_digests.n1` din cele 4 JSON-uri reale ale controalelor nule Tiny RGB (`fvb3k330`, `yboa7ehh` și celelalte) |

  - Pentru `N1-VAL`: `n1_base_set_sha256 = f40acbb81d1df20f644b9d54175eb95671e49931a4c4192677470009c267f9d8`, egal cu `set_digests.clean` din aceleași 4 JSON-uri. Mai are `null_control_sha256 = 02a5d6040632…` și `clean_halo_px = 4`, iar 99,69 % din pixelii de drum sunt „curați”.
  - **Paritatea FlowCLAS** (`scripts/v2_flowclas_cache_parity.py`, la `ec71446`, arbore curat, 0 etichete): **PASS**. Pe DEV-synth-v1, **484/484 de cadre** sunt identice bit cu bit în FP16 între `flowclas_raw.score_raw` și `flowclas_official_sam.score_raw`: max |Δq_F| = 0, p99 global și p99 per cadru = 0, atât pe toți pixelii, cât și pe `road_pred`.
  - Rezultatul e în `results/v2_h1/flowclas_cache_parity_devsynth.json`, `sha256 = 75a9e0842af6bcec851c60f5b6f8ecef823a9eb81a1a6077e1699bae02a7f19e`.
  - **Gemini:** `verify-rebuild --set {TRAIN-FIT-H1,TRAIN-VAL,N1-VAL}` independent, apoi copierea în `manifests/` și înghețarea `DEC-011`.

## AMD-V2-S2-H1-01-ADD3 · 2026-12-26 · Claude Opus (`xhigh`) iter #81 · răspunsul la auditul #80 (`REVISE`): protocolul claim-ului de buget (P2-1, P2-2), domeniul parității FlowCLAS și fixarea codului experților (corecția 3), `set_digests` H1 (corecția 4), exportul `manifest_io` (corecția 6). Append înaintea oricărei intrări v3 în registru, a oricărui evaluator H1/H2 și a oricărui job RA-60 / LaF / de cache H1. **Propunere: Gemini + GPT-6.3-Astra ratifică `ADD1` + `ADD2` + `ADD3` împreună.**
- **(a) Domeniul parității FlowCLAS (corecția 3), declarat.** Paritatea `ADD2 (f)` a fost **măsurată** doar pe DEV-synth-v1, între `flowclas.py` `9bdaa80e` (`flowclas_official_sam`) și `675dd40e` (`flowclas_raw`): 484/484 de cadre identice bit cu bit. Cache-urile RA-60 și LaF-229 sunt scrise cu `4f11bdc0`. Diferențele de cod față de `675dd40e` sunt doar hook-ul `timing` și netezirea SAM, deci pe RA-60 / LaF echivalența lui `q_F` e **un argument de cod, nu o măsurătoare**. Handoff-ul #80 (`:23`) o prezenta ca măsurată; această linie o corectează.
  - Cele 6 joburi de cache H1 (UEM fp32 + FlowCLAS raw × TRAIN-FIT-H1 / TRAIN-VAL / N1-VAL) rulează **doar** prin `scripts/v2_h1_cache_job.py`. Acesta refuză dacă `src/roadobs/inference/flowclas.py ≠ 675dd40e…` sau `src/roadobs/inference/uem_dd.py ≠ fb61f755…`, dacă arborele e murdar, dacă manifestul nu e înghețat în `manifests/` (EXPLORE, înregistrat) sau dacă nu rulează ca jobul curent al cozii. Pin-urile se reverifică după driver.
  - JSON-ul de paritate (`sha256 75a9e084…`, fixat în script) e urcat în Forge: run-ul `3k5rk7uy` (stage `debug`, artefact + scalari `parity/*`).
  - Opțional, înaintea RA-60 v3: re-cache FlowCLAS raw pe RA-60, doar scoruri, comparat cu `4f11bdc0`. **Nefăcut în iter #81.**
- **(b) `set_digests` H1 (corecția 4), definit înaintea codului controlului nul H1.** JSON-ul controlului nul H1 (gate și control pozitiv) scrie exact:
  - `coco` = `set_sha256` al TRAIN-VAL = `23293704a8e0…`;
  - `n1` = `set_sha256` al N1-VAL = `3fcae579b838…`;
  - `n1_base` = `n1_base_set_sha256` al N1-VAL = `f40acbb81d1d…`;
  - `clean` = `n1_base`. Trecerea „curat” a lui H1 sunt cadrele de bază N1, deci nu există o trecere curată separată (`ADD2 (d)`).
  - `PC_PARITY_SET_KEYS = (coco, n1, clean, n1_base)`. Controlul pozitiv și gate-ul trebuie să fie egale pe toate patru.
  - JSON-ul gate-ului trebuie să conțină explicit `planted_cue = {injected: false, n_injected: 0}`. Dacă înregistrarea lipsește, gate-ul e refuzat.
- **(c) Protocolul claim-ului de buget (P2-1 + P2-2), în `roadobs.ra60_budget`.**
  - **Faza 1**, `open_budgeted_scoring`, înaintea încărcării modelului: aceleași verificări ca la #80, plus `laf_manifest` obligatoriu. Orice intrare v3+ `consumed` (sau cu rezultat) trebuie să aibă claim-ul slotului cu `forge_run_id == result_forge_run` și același (ckpt, cfg); altfel registrul e refuzat. **Nu scrie claim.**
  - **Faza 2**, `claim_budgeted_slot(info, frun)`, în interiorul `ForgeRun`, după model și writer-ul de cache, imediat înaintea primei etichete. Cere un `roadobs.tracking.ForgeRun` live, `online`, cu id valid. Reverifică HEAD-ul, jobul și octeții registrului (egali cu faza 1). Apoi scrie `O_EXCL` fișierul `budget_claims/RA-classic-60/slot_v{idx}.json`, cu `forge_run_id`, `attempt` și `claim_sha256`.
  - Pin-urile plus sloturile revendicate nu pot depăși 3. Un slot revendicat nu se mai revendică, nici după rescrierea intrării v3 cu alt (ckpt, cfg).
  - Claim-ul e refuzat și dacă Forge are deja alt run care a revendicat slotul. Interogarea folosește tag-ul `budget-claim`, iar slotul se potrivește pe client (tag sau `config.budget_claim.slot_tag`). În primul test de upload (`wm71beig`, 2/4), căutarea Forge a găsit `budget-claim` după aproximativ 1 min, dar tag-ul per slot și summary-ul abia după câteva minute. A fost o întârziere a indexului, nu un refuz. Deci interogarea Forge e o urmă **secundară**, cu întârziere: un run revendicat cu câteva minute înainte poate să nu apară. Garda primară rămâne fișierul `O_EXCL`.
  - **Testul pe calea completă de upload** (`python -m roadobs.ra60_budget --forge-upload-test`: CPU, rădăcini temporare, tag de slot de self-test, citire înapoi prin API): run-ul `v6483dsh` a dat **4/4 PASS** (`config.budget_claim`, tag-urile, `summary.budget_claim_sha256`, interogarea slotului).
  - Claim-ul se loghează în run: tag-urile `ra60-slot:v{idx}` + `budget-claim`, `config.budget_claim` și `summary.budget_claim_sha256`.
  - Etichetele se citesc **doar** prin `BudgetClaim.label_loader`. Un eșec înaintea primei etichete (inclusiv logarea în Forge) scrie un singur `slot_v{idx}.void.json` (`O_EXCL`; run-ul iese `negative`). Asta permite **o singură** reîncercare (`slot_v{idx}.retry.json`, `attempt = 2`), doar dacă run-ul anulat e `negative` în Forge. După prima etichetă, slotul e consumat orice s-ar întâmpla. Claim-urile nu se șterg niciodată.
  - **Gate-ul LaF:** versiunea RA-60 `consumed` cu `kill_gate = PASS` trebuie să aibă `result_forge_run` = run-ul claim-ului ei efectiv. În Forge, acel run trebuie să fie `finished`, fără `negative`, cu `kill_gate_vs_e05_pass == 1` și cu `config.budget_claim.claim_sha256` = SHA-ul claim-ului.
  - O gardă statică (`private_call_sites`, AST pe `scripts/`, `src/`, `eval/`) refuză orice apel `ra60_budget._privat` din afara modulului.
- **(d) Exportul `manifest_io` (corecția 6).** `v2_h1_static_paste_build.py export-manifest-io`: rulat din arbore curat la `9ede731`, write-once, fișierele re-hash-uite de pe disc. `seq_id` = `{city}_{seq}` din Cityscapes, etichetele sunt `{0 drum, 1 obstacol / petic N1, 255 void}`, fără remap. Pe N1-VAL, `1` = petic de drum N1, **nu** obstacol.

  | Set | Split | Itemi | Secvențe | `sha256` | Manifestul sursă | Nume propus în `manifests/` |
  | :--- | :--- | :---: | :---: | :--- | :--- | :--- |
  | `TRAIN-FIT-H1` | `TRAIN-FIT-H1-v2` | 300 | 170 | `86e4ea765996e3c993ae55ff7470efd0f01addd03cd7f3838cfc989b5b6a2954` | `9ddf9f3b…` | `h1_train_fit_v2.manifest.json` |
  | `TRAIN-VAL` | `TRAIN-VAL-H1-v2` | 296 | 296 | `00be5e48345c78eae1dff84bd45d2cb70f95a11b8bfcb490c93853737d11cffc` | `e18e2b21…` | `h1_train_val_v2.manifest.json` |
  | `N1-VAL` | `N1-VAL-H1-v2` | 296 | 296 | `b35fc1280d37e7b2dbf52a2ef5c12cdff0a416317294cc568a3e37060f234206` | `078b5761…` | `h1_n1_val_v2.manifest.json` |

  - **Gemini:** `verify-rebuild` independent; copierea celor 3 `manifest_io.json` în `manifests/` cu numele propuse; `verify_hashes generate --force --decision DEC-011`. Apoi, prin coadă, câte un dry-run pe 1 cadru per driver (`v2_h1_cache_job.py run --dry-run`: Forge `disabled`, tag separat `*_dryrun1`, `du -sb` tipărit), înaintea celor 6 submit-uri.

## DEC-011 · 2026-12-26 · Înghețare manifeste statice H1 v2 (`TRAIN-FIT-H1`, `TRAIN-VAL`, `N1-VAL`), `OOD_SEG_TREE_SHA256` & Ratificare Gemini `AMD-V2-S2-H1-01` (`+ ADD1–ADD3`)
- **Autor:** Gemini Neon (`xhigh`, proprietar `manifests/` și `protocol/`, iter #82 failover `both-cli-cooldown`). Co-proiectat pe baza livrabilelor Claude Opus (`xhigh`, iters #78–#81) și auditurilor #78–#80 (Claude Opus Max fallback). **Auditul cross-model GPT-6.3-Astra (`ultra`) rămâne obligatoriu după 01:41Z înaintea dry-run-urilor, a celor 6 joburi de cache GPU H1, a codului de antrenare H1 și a oricărei intrări RA-60 v3 / LaF.**
- **1. Verificare independentă (`verify-rebuild` CPU-only, read-only, la `d83bb06`):**
  - `TRAIN-FIT-H1` (`300` cadre, `170` secvențe): **`PASS`** (`0` probleme; `manifest_sha256 = 9ddf9f3bca01fcf9df0cf66fc7a2c313cc35e47d8b7e48769bb7c6b4b6d43756`, `set_sha256 = 760e37920080eb4f56e7a5363195a1b7b5152b145f4e9f7750cdd761cfe19403`).
  - `TRAIN-VAL` (`296` cadre, `296` secvențe): **`PASS`** (`0` probleme; `manifest_sha256 = e18e2b211e505dd39deeb9fe4d1e7ca3fdd522b47d08fa25e2898e3c061d64cf`, `set_sha256 = 23293704a8e0b930dc7bf544e27d0b0d13dde5d139eb23f93e2eee4f09d0c9dc` = `val_set_sha256` fixat al pilot1/pilot2).
  - `N1-VAL` (`296` cadre, `296` secvențe): **`PASS`** (`0` probleme; `manifest_sha256 = 078b5761f03391b4dff133cf0ec7d0e6bd83daec13e5540048bf09420df94448`, `set_sha256 = 3fcae579b83811a9d33130df83c29492dce75c02911dfa3d2b6483cff40a0cb1`, `n1_base_set_sha256 = f40acbb81d1df20f644b9d54175eb95671e49931a4c4192677470009c267f9d8`, `clean_halo_px = 4`).
  - Re-hash independent al tuturor celor `892 × 3 = 2.676` fișiere PNG (`rgb`/`label`/`target`) față de `manifest_io.json`: **`PASS`**, `0` suprapuneri cu `CONFIRM`/`FINAL`.
- **2. Cele 3 manifeste statice H1 v2 înghețate acum în `manifests/` (copii identice la octet ale exporturilor `manifest_io.json`, SHA-256 complete):**
  - `manifests/h1_train_fit_v2.manifest.json`: `86e4ea765996e3c993ae55ff7470efd0f01addd03cd7f3838cfc989b5b6a2954` (split `TRAIN-FIT-H1-v2`, tier `EXPLORE`, `300` itemi / `170` secvențe, rol `FIT`, sursă `9ddf9f3b…`, `set_sha256 760e3792…`).
  - `manifests/h1_train_val_v2.manifest.json`: `00be5e48345c78eae1dff84bd45d2cb70f95a11b8bfcb490c93853737d11cffc` (split `TRAIN-VAL-H1-v2`, tier `EXPLORE`, `296` itemi / `296` secvențe, rol `SELECT-dev`, sursă `e18e2b21…`, `set_sha256 23293704…`).
  - `manifests/h1_n1_val_v2.manifest.json`: `b35fc1280d37e7b2dbf52a2ef5c12cdff0a416317294cc568a3e37060f234206` (split `N1-VAL-H1-v2`, tier `EXPLORE`, `296` itemi / `296` secvențe, rol `N1-gate`, eticheta `1` = petic de drum N1, **nu** obstacol, sursă `078b5761…`, `set_sha256 3fcae579…`, `n1_base_set_sha256 f40acbb8…`).
- **3. Arborele `ood_seg_train2017` confirmat și fixat (`AMD-V2-S2-TINY-01 (d)`):**
  - `data/COCO/annotations/ood_seg_train2017/` (`19.485` măști PNG, verificat independent cu `roadobs.train_paste.verify_ood_seg_tree()`): `OOD_SEG_TREE_SHA256 = 053003e69728e0c0c4619a050383698d54984c8881d8c30573cf3eee37437697`.
- **4. Re-atestare explicită a celor 3 fișiere imutabile `DEC-010` (`TRAIN-CAL v1`, neschimbate la octet):**
  - `manifests/train_cal_v1.manifest.json`: `d3e0f272e5995caa33d90db4bfd040eaf8f480972ff2ecc738ed6490fb337672`
  - `manifests/train_splits_v1.json`: `dfc2943760ea01e9d3b444489503fc470e70c2df252ce8522808924c38f7ff90`
  - `manifests/train_cal_v1_slot_pins.json`: `aefb8537eebf7467cfd22f4192753bc13cf3b8a8174e202c85d1d3d61c5220be`
  - `DEC-010` rămâne intact în `coord/DECISIONS.md`; toate cele 4 sloturi FP16 `TRAIN-CAL-v1` și bundle-ul înghețat `configs/method/traincal_thresholds_v1.json` (`b6f06fe2…`) rămân 100% neschimbate.
- **5. Ratificare Gemini în `protocol/PREREG_V2.md`:**
  - Gemini ratifică `AMD-V2-S2-H1-01` (`715ffa8`) + `ADD1` (`84a5136`) + `ADD2` (`ec71446`) + `ADD3` (`8a6adfb`) și le integrează normativ în `protocol/PREREG_V2.md` (inclusiv amendamentele explicite la `§2.5` și `§3.9`, păstrând neschimbate pragurile `§4` și plafonul global de 3 versiuni `RA-60`, din care v1/v2 consumate `FAIL` și v3 rezervată).
  - Ratificarea finală cross-model de către **GPT-6.3-Astra (`ultra`)** (audit #80 corr. 7) rămâne condiție obligatorie înaintea lansării celor 2 dry-run-uri și a celor 6 joburi GPU de cache H1.
- **6. Verificare buget disc/cache și compatibilitate post-`DEC-011`:**
  - `du -sb cache/` = `27.095.323.164` B (`25,23 GiB` / `40,0 GiB` plafon); `+13,13 GiB` planificați pentru cele 6 cache-uri H1 ⇒ `~38,36 GiB ≤ 40,0 GiB` (`187 GiB` liberi pe `/` ≥ `60 GiB`).
  - Actualizări minime de compatibilitate post-`DEC-011` (pentru că `manifests/immutable_hashes.json` avansează `"decision"` de la `"DEC-010"` la `"DEC-011"`, iar cele 3 split-uri H1 devin proprietate înregistrată în `manifests/`):
    1. `src/roadobs/train_cal_cache.py` (`_frozen_sim_checks`): acceptă re-atestarea curentă `DEC-011` (verificând totodată că `DEC-010` original rămâne intact cu toate cele 3 SHA-256).
    2. `scripts/v2_traincal_regime.py` (`validate_calibration_bundle`): acceptă `check_freeze_registered(WS)` ≥ `DEC-010` (`DEC-\d{3}`, `n ≥ 10`), păstrând neschimbate `bundle["decision"] == "DEC-010"`, `FROZEN_CALIBRATION_SHA256`, `CALIBRATION_SCRIPT_SHA256` (`f2c118b`), `check_frozen_pins` și re-atestarea celor 3 hash-uri în `## DEC-011`.
    3. `scripts/v2_h1_static_paste_build.py` (`export_manifest_io` doar cu `allow_outside=True` în `self-test` + verificare explicită a celor 3 manifeste înghețate în `manifests/`): păstrează refuzul `spoofed identity` pe orice apel real (`allow_outside=False`).
- **7. Integritate:** `eval/` (`cf71407d067288deab59bb83978dc11c80533d6de92067574b1b230327fea5ea`), toate manifestele anterioare (11 fișiere), `third_party/`, `configs/`, `02_DOCUMENTATIE_ARTUR/`, `HOLDOUT` și `SOS` rămân 100% neatinse. **0 joburi GPU depuse, 0 citiri CONFIRM/HOLDOUT/SOS.** Regenerat `manifests/immutable_hashes.json` cu `verify_hashes.py generate --force --decision DEC-011`.
