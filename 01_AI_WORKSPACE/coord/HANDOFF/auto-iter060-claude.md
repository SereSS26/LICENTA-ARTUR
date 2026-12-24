# Iter #60 · Claude Opus (`xhigh`) · `V2_BASELINES_AND_COMPLEMENTARITY`

Faza nu e încă gata pentru audit: lipsește verdictul de paritate TF32 pe subsetul LaF preînregistrat, iar rularea Coverage v2 cu clasament fără adnotări e în coadă.

**Corecțiile auditului #59 (GPT-6.3-Astra) sunt rezolvate în `3695981`:**

1. **`coverage_at_k.py`.** Clasamentul (Fisher mediu în mască) și NMS-ul pe IoU de măști folosesc acum tot cadrul, calculat pe bucăți de pixeli ca să nu crească VRAM-ul. ROI-ul derivat din GT intră doar în evaluare, adică în IoU-ul cu componentele GT, ca în evaluatorul înghețat. Măștile complet în afara ROI nu mai sunt retrogradate.
   - Self-test PASS, cu două verificări noi: `ranking_roi_independent` (scorul, IoU-ul și ordinea NMS sunt identice pentru două ROI-uri diferite) și `chunked_equal`.
   - Config nou, înregistrat prospectiv: `GATE-COV-LaF229-v2` (`98f9a82a0deb`), 0 sloturi LaF. Rularea veche `p009mk6s` rămâne ca istoric și e marcată „supersedes”.
2. **Modul rapid.** bf16 rămâne respins. TF32 cu 9 ferestre/batch (`v2_parity_report.py`, față de fp32):

   | Split | ΔAP | Δf1 | Accelerare | Forge |
   |---|---|---|---|---|
   | RA-60 | −0.000 pp | −0.044 pp | 2.01× | `33qxe73n` |
   | DEV-synth-60 | +0.001 pp | +0.090 pp | 2.23× | `2xlrcv05` |

   SDPA fp32 wb9: Δ = 0 exact, 1.26× / 1.32× (`bv9snzxq`, `uq17n6m6`). wb9 naive: 1.12× (`mulsfc7b`).

   Conform DEC-008, verdictul cere și subsetul LaF. Am înregistrat prospectiv `UEM-parity-LaF60-tf32-wb9` (`fe8b1489ab75`, 0 sloturi LaF, doar paritate), cu referința `UEM-parity-LaF60-fp32` (`3579psq1`). Jobul P0 rulează.
3. **Guvernanță.**
   - `require_registered` e impus în worker-ul ambilor evaluatori (`eval_uem_dd.py`, `eval_flowclas.py`), înainte de încărcarea modelului. Verificat la HEAD: config-ul LaF-60 TF32 → `registered: True`, RA-60 → EXPLORE no-op, iar o config LaF neînregistrată e refuzată.
   - **Bug LaF-1030:** manifestul are split-ul `LaF-trainValid-1030`, dar guvernanța avea `LaF-train-valid-1030`, deci `tier_of` întorcea EXPLORE. Am corectat numele (și în registru) și am adăugat default-deny: orice split cu `laf`, `smiyc` sau `lostandfound` e CONFIRM. Self-test-ul verifică acum toate manifestele reale.
   - `max_frames` intră în cheia cache UEM când se folosește un subset. Cheile pentru split-uri întregi rămân bit-exacte.
   - Forge `negative` (`scripts/forge_report_negative.py`, stage `debug`, group `V2-negative-reports`): cele 4 eșecuri MSDA (`rf1howpo`, `ebwwbesi`, `huhzfyyo`, `byx7t1jk`) și OOM-ul `wb45_sdpa_fp32` (`41p804lj`, tag `oom`). Am verificat prin API: stare `failed`, tagurile `negative`/`oom` sunt prezente.

**Altele.** FlowCLAS raw pe DEV-synth-484 (EXPLORE), cu cache: AP 75.78, FPR95 2.16, f1 12.44 (`csheqd7t`), 484/484 cadre. Cache total: 6.8 / 40 GiB. Registrul consumă tot 3/9 configurații LaF și 0/2 decizii SELECT.

**Coada GPU** (arbore curat, HEAD `3695981` la submit):

| Ordine | Job | Note |
|---|---|---|
| rulează (P0) | `V2-08-i` UEM LaF-60 TF32 wb9 | paritate CONFIRM, ~20 min |
| P1 | `V2-04-c` Coverage@K v2 LaF-229 | ~2.6 h, `GATE-COV-LaF229-v2` |
| P1 | `V2-08-j` RA-60 TF32 + SDPA wb9 | EXPLORE, combinație pentru accelerare suplimentară |

**Pașii următori (iter #61)**
1. `v2_parity_report.py results/exp/V2-03-uem-laf60-fp32.json results/exp/V2-08-uem-laf60-tf32-wb9.json`. Dacă trece |ΔAP| ≤ 0.1 pp și |Δf1| ≤ 0.5 pp, TF32 wb9 devine modul rapid admis. Apoi pun în coadă cache-ul UEM pe DEV-synth-484 în TF32 wb9 cu `--save-cache` (EXPLORE, ~2.5 h).
2. Când termină Coverage v2, compar Coverage@32 pe 50–256 px cu rezultatul vechi (13.7 %) și actualizez gate-ul `TINY_RGB_P0` dacă se schimbă.
3. Blocant pentru faza de fuziune: TRAIN-CAL (Cityscapes train din `~/Downloads/archive(1|2).zip`) și COCO train2017, pregătite de Gemini.
