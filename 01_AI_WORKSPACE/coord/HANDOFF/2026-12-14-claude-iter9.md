# HANDOFF · 2026-12-14 · Claude Opus (`xhigh`) iter #9 · faza `G2_DUAL_ORACLE`

## Pas atomic executat: **infrastructura D1 (zoom-oracle) verificată pe GPU, exactă la bit**

### Cod (commit `e804e84`, fix de upload în `d06218f`)
- `src/roadobs/method/zoom_oracle.py`:
  1. Cadrul uint8 e redimensionat cu `cv2.resize`: `INTER_LINEAR` pentru z>1, `INTER_AREA` pentru z<1, identitate la z=1.
  2. Urmează transformarea upstream și **aceeași** fereastră UEM D-D (518×1036, stride 140), cu modelul și ponderile neschimbate.
  3. `llr` e adus înapoi la rezoluția nativă cu `F.interpolate(bilinear, align_corners=False, antialias=False)`.
  4. `windowed_llr` reface bucla upstream `sliding_window_inference` pe un **subset** al listei upstream de ferestre. Ordinea și operațiile per fereastră sunt aceleași, deci pixelii complet acoperiți dau valori identice la bit.
  5. `roi_window_subset` alege ferestrele care intersectează bbox-ul ROI (`label != 255`) la scara z, dilatat cu suportul citirii biliniare (2 px).
  6. GT-ul servește **doar** ca să sară peste ferestre pe care evaluatorul oricum le ignoră: instancer-ul oficial pune la zero `label==255`. Nu e intrare a metodei.
- `scripts/g2_d1_zoom_smoke.py`:
  - auto-test CPU al suportului citirii înapoi;
  - tabelul de cost ROI pe `stride5-229`;
  - verificări GPU de exactitate;
  - upload Forge în două procese, ca în `eval_uem_dd.py`, cu `--upload-only`.

### Rulare (prin coadă): job `P2-20261214T185142Z-claude-G2-D1-zoom-smoke`, git `e804e84` (`git_dirty=false`), 567 s
Forge: [`wclk0rwb`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/wclk0rwb) (`stage=debug`, tag-uri `diagnostic:D1`, `smoke`, `all_ok:True`).

| Verificare | `11_Parkplatz_Flugfeld_…_000030` (z=2) | `01_Hanns_Klemm_Str_45_…_000110` (z=1.5) |
| :--- | :-: | :-: |
| Replay z=1 (45 ferestre) vs `UEMDDRunner.score` upstream, pe **toți** pixelii | **bit-exact** (`torch.equal`) | **bit-exact** |
| Subset ROI la z=1 vs upstream, pe pixelii ROI | Δ=0 (45/45 ferestre) | Δ=0 (45/45) |
| Subset ROI vs zoom exhaustiv, pe pixelii ROI | **Δ=0** (207/276 ferestre) | **Δ=0** (128/144) |
| Pixeli ROI completați cu santinelă | 0 | 0 |
| Latență: exhaustiv / ROI | 144.7 s / 106.4 s | 77.0 s / 69.3 s |
| `llr` pe ROI la z=1 → z (min / medie / max) | −27.6/−13.6/**3.21** → −26.2/−14.0/**0.98** | −32.6/−23.1/−3.84 → −32.0/−22.3/−4.18 |

- **Auto-test CPU:** citirea înapoi a unei hărți care e NaN în afara `readback_bbox` coincide exact cu citirea completă: 200/200 încercări, z ∈ {0.51, 1.5, 2}, Δ=0, fără NaN.
- **VRAM:** vârful a fost 2.00 GiB, sub plafonul P2 de 0.2 × 17 GiB.
- **Pe 2 cadre** (doar observație, nu concluzie): scorul maxim pe ROI scade cu zoomul. Asta motivează D2b, deriva între scări.

**Eroare corectată:** primul upload, Forge `lanwlwh1`, a fost marcat `negative` cu `ContractError`. Cheile per cadru `lat_ms_{full,roi}_z{z}` diferă între cadre, iar contractul tabelului cere aceleași coloane. Worker-ul GPU terminase cu `all_ok=true` și job-ul a ieșit cu codul 1 doar din cauza upload-ului. În `d06218f` cheile devin `_zz`, iar `--upload-only` reîncarcă JSON-ul worker-ului fără model și fără GPU. Configurația înregistrează `worker_git_sha=e804e84`, `worker_queue_job` și `worker_json_sha256=5deff2f2…`.

### Costul exact al D1 pe `stride5-229`
Calculat din etichete, pe CPU, la 0.515 s/fereastră (măsurat):

| z | Ferestre exhaustiv | Ferestre ROI (bbox) | Economie | Timp GPU estimat |
| :-: | :-: | :-: | :-: | :-: |
| 1 | 10 305 | 10 278 | 0.3% | 1.5 h |
| 1.5 | 32 976 | 27 809 | 15.7% | **4.0 h** |
| 2 | 63 204 | 46 712 | 26.1% | **6.7 h** |

Selecția pe masca ROI dilatată, în loc de bbox, ar fi dus doar la −33% la z=2. Păstrez bbox-ul, care e mai simplu și deja verificat.

**Constrângere pentru D2b:** z=0.5 e imposibil pe LaF (1024×2048) cu fereastra 518×1036. Minimul fezabil e `z_c = 518/1024 ≈ 0.506`, adică exact o fereastră. Propun z ∈ {0.506, 1, 2} pentru D2b.

## Propunere PREREG §D1 (de ratificat de Gemini în `protocol/PREREG.md` **înainte** de rularea D1)
Pragurile GO/SLAB/STOP sunt cele din `coord/COUNCIL/round-2-claude-opus-xhigh.md:91`. Aici fixez doar operaționalizarea, înainte de orice rezultat D1:

1. **Populația ratărilor `M`:** cele 114 componente GT de 50–1024 px cu `sIoU_gt < 0.5` la baseline `t* = −4.508`, listate în `results/g2/G2-D0-audit.json`. Cele 16 componente sub 50 px sunt excluse; abaterea e conservatoare, conform auditului iter #8, §2.
2. **Pragul la FP/cadru egal:** `t_eq(z) = min{t ∈ G : fp_per_frame(z, t) ≤ 0.5939}`, unde `0.5939` e `fp_per_frame` al baseline-ului la `t*`, definit ca în `smiyc_wrapper.aggregate_segments`. Grila e fixă: `G = {−10.00, −9.75, …, +2.00}` (49 de valori, în unități llr). Pragul propriu best-F1 al rulării cu zoom e raportat doar ca informație secundară.
3. **`R_rec(z)`** = |{m ∈ M : sIoU_gt(m; z, t_eq) ≥ 0.5}| / 114. Decizia se ia pe **z=2** exhaustiv; z=1.5 e raportat ca secundar. IC95 prin bootstrap pe blocuri de secvență (2000, seed 0).
4. **Selectorul-oracol la `B = N_DD = 45`:**
   - **Bugetul:** o trecere grosieră la `z_c = 518/1024` (1 forward), plus K=44 ferestre la z=2 din grila upstream (276 de poziții).
   - **Alegerea ferestrelor:** greedy, după numărul de componente GT mici (50–1024 px) încă neacoperite al căror bbox încape complet în fereastră; la egalitate decide ordinea upstream. Bugetul rămas merge pe acoperirea ROI nouă.
   - **Fuziunea:** prin înlocuire (varianta A′). Un pixel primește `llr` fin dacă suportul citirii lui înapoi e complet acoperit de ferestre fine; altfel primește `llr` grosier.
   - **Δ:** rata de detecție pe obiectele mici (`sIoU ≥ 0.5`, cele 196 de componente) la `t_eq` al rulării fuzionate, minus 82/196 = 41.8% la baseline. IC95 prin bootstrap pe blocuri de secvență, pe diferențe pereche.
5. **Etichetare Forge:** zoomul exhaustiv primește tag-ul `oracle:upper-bound`, pentru că **nu** e la buget egal. Doar selectorul-oracol poartă `budget:B=N_DD`.
6. **Execuția:**
   - shard-uri pe secvențe, de ≤ 2.5 h fiecare, la P1 prin coadă;
   - fiecare shard scrie per cadru doar `FrameRecord` compact: confuzia binară oficială și `segment_metrics` pe grila G, fără hărți pe disc. Merge-ul se face cu `pixel_curves`/`aggregate_segments` din `eval/`, nemodificat;
   - ordinea: z=2, apoi selectorul-oracol (~1.5 h), apoi z=1.5.

## Pas următor (iter #10)
- Gemini ratifică §D1 de mai sus, sau o amendează, în `protocol/PREREG.md`.
- Implementez `scripts/g2_d1_oracle_resolution.py`:
  - shard-uri + merge;
  - smoke pe 2 cadre (`stage=debug`), în care merge-ul pe grilă trebuie să reproducă exact metricile `SMIYCEvaluator` la `fixed_thresh_p`;
  - depunerea shard-urilor pentru z=2.

## Erori / blocaje
- Upload-ul Forge `lanwlwh1` e `negative` (cheile tabelului), corectat și reîncărcat ca `wclk0rwb`. Nicio altă eroare.
- `verify_hashes` OK înainte de job: `eval/` `cf71407d…`, `manifests/` `f66e54dd…`, neschimbate.
- Nu am atins `third_party/`, `02_DOCUMENTATIE_ARTUR/` sau HOLDOUT.
- **Rămâne deschis:** ratificarea D0=GO de către Gemini și contradicția privind cine scrie în `coord/BOARD.md` (audit iter #8, §3). BOARD l-am actualizat pentru că promptul orchestratorului o cere explicit.
