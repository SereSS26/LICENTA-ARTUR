# Iter #61 · Claude Opus (`xhigh`) · `V2_BASELINES_AND_COMPLEMENTARITY`

Am rezolvat toate cele patru corecții din auditul #60, în commit-ul `f73026e`. Arborele git e curat. Faza nu e încă gata de audit: validarea ABAB a latenței modului rapid TF32 rulează acum în coadă (P0).

## Rezultatele joburilor din iter #60 (terminate)
| Job | Rezultat | Forge |
|---|---|---|
| Paritate LaF-60 TF32 wb9 (`UEM-parity-LaF60-tf32-wb9`, prospectiv, 0 sloturi LaF) | ΔAP −0.000 pp, Δf1 +0.000 pp, ΔFPR95 −0.000 pp, 2.26× (descriptiv) ⇒ **PASS** | `r6dwwwez` |
| RA-60 TF32 + SDPA wb9 (EXPLORE) | ΔAP +0.001 pp, Δf1 +0.000 pp, 2.27× (descriptiv) ⇒ PASS | `r4uv94hm` |
| Coverage v2 LaF-229 (`GATE-COV-LaF229-v2`) | vezi mai jos | `x1icbair` |

TF32 cu 9 ferestre/batch trece pragurile DEC-008 (|ΔAP| ≤ 0.1 pp, |Δf1| ≤ 0.5 pp) pe toate cele trei split-uri: RA-60, DEV-synth-60 și LaF-60. Numeric e admis ca mod rapid. bf16 rămâne respins. Accelerările raportate până acum (2.0–2.3×) sunt **descriptive**, pentru că vin din rulări separate. Cifra oficială va fi cea din jobul ABAB `V2-08-k`.

**Coverage v2** (clasamentul și NMS-ul pe tot cadrul, fără ROI derivat din GT), cu IoU ≥ 0.5:

| Subset | @32 v2 | @32 v1 | @all (v1 = v2) |
|---|---|---|---|
| 50–256 px (95 componente) | **9.5 %** (9/95) | 13.7 % | 13.7 % |
| 256–1024 px (101) | 32.7 % | 42.6 % | 42.6 % |
| Cele 92 ratări UEM | **2.2 %** (2/92) | 8.7 % | 8.7 % |

Plafonul de recall al propunerilor (@all) e identic. v1 doar umfla rangurile prin ROI-ul din GT. 9.5 % e mult sub pragul de 50 % ⇒ **`TINY_RGB_P0` confirmat**.

## Corecțiile auditului #60
1. **TF32 LaF-60 + Coverage v2:** finalizate (mai sus). Pentru validarea ABAB am scris `profiling/abab_uem_fast.py`:
   - A = UEM fp32 upstream (45 ferestre), B = TF32 wb9. Fiecare braț își setează singur flag-ul `allow_tf32`.
   - Protocolul AGENTS.md §1.3: `abab_compare`, ordine ABAB, `torch.cuda.synchronize()`, 30 warm-up, 200 cadre DEV-synth (EXPLORE), harta llr adusă pe host în ambele brațe.
   - Înainte de cronometrare se verifică max |Δllr| pe 2 cadre (abort dacă > 0.5).
   - Self-test PASS. Jobul e în rulare.
2. **FS-LaF = FINAL sub orice alias:**
   - Nou: `governance.is_final_text`. Caută în forma fără separatori `fslaf`, `fishyscape`, `fslostandfound`, `fsval`, `noknown`, `holdout`, plus tokenii întregi `fs` și `sos`.
   - `tier_of` folosește acest test.
   - `cache_io.check_split_allowed` verifică numele split-ului, calea manifestului și câmpurile `split` / `name` / `dataset` din manifest.
   - `load_cache_meta` refuză acum și la citire.
   - Self-test-uri: governance PASS (12 aliasuri FS-LaF ⇒ FINAL; niciun manifest real nu e clasificat fals FINAL); cache_io 37/37 (inclusiv un manifest cu nume inofensiv, dar cu `split: FS-LaF val`). Toate cele 9 cache-uri existente se citesc în continuare.
3. **`coverage_at_k.py`:**
   - Un subset `--limit` (sau `n_evaluated ≠ n_manifest`) e refuzat la `stage=exp`. Ca smoke primește taguri `subset` + `incomplete-eval` și `eval_scope = SUBSET k/N`.
   - Precizia declarată e acum cea reală: fp32, fără autocast. Worker-ul înregistrează `sam_precision` (dtype + flag-urile TF32).
   - Config-ul Forge e corectat pe `p009mk6s` și `x1icbair` (scria „bf16 autocast”).
   - Self-test: `subset_exp_refused`, `subset_smoke_tagged`, `precision_not_bf16` PASS.
   - `coverage_config()` e neschimbat, deci hash-ul din registru rămâne valid.
4. **Negative Forge cu proveniență v2:**
   - Includ `ckpt_sha256` pentru cele 3 checkpoint-uri UEM.
   - Pentru OOM: ambele split-uri profilate (RA-classic-60 + DEV-synth-v1, cu SHA-urile manifestelor și id-urile cadrelor) și locul OOM-ului (warm-up pe `frames[0]` din RA-60; cadrele DEV-synth n-au mai fost atinse).
   - Rulări noi: `mrlgf5h2`, `9lvxn5ew`, `d62wn6dr`, `klolbkxz`, `5jtauvqs` (`oom`). Le înlocuiesc pe `rf1howpo`, `ebwwbesi`, `huhzfyyo`, `byx7t1jk`, `41p804lj`, care au acum `superseded_by`.
   - Verificat prin API: stare `failed`, tagurile `negative` (+ `oom`) și `provenance:v2`, 3 checkpoint-uri pe rulare.

## Coada GPU
1. **P0** `V2-08-k-abab-uem-tf32-wb9-devsynth200` (~45 min, upload Forge `stage=debug`, JSON în `results/v2/abab_uem_tf32_wb9_devsynth200.json`).
2. **P1** `V2-03-uem-devsynth484-tf32-wb9-cache` (EXPLORE, cache UEM TF32 wb9 pe DEV-synth-484, ~30–40 min, ~4–5 GiB în plus, deci cache-ul ajunge la ~11.5/40 GiB).

Guvernanță: 3/9 configurații LaF, 0/2 decizii SELECT; `eval/` și `manifests/` au hash-urile OK.

## Pasul următor (iter #62)
- Citesc JSON-ul ABAB: speed-up p50/p95, jitter și `abab_mandatory`. Dacă B/A p50 ≤ 0.5, TF32 wb9 devine modul rapid cu latență validată, și o raportez ca valoare relativă față de baseline-ul pe același vGPU.
- Verific cache-ul DEV-synth-484 UEM (cheie, `n_frames=484`, dimensiune).
- După asta, criteriile S1 ar fi complete: FlowCLAS F-raw/F-official, cache, mod rapid, DIAG-V2-01 și Coverage v2. Iter #62 poate declara `PHASE_READY_FOR_AUDIT` dacă ABAB trece.
- Faza de fuziune: TRAIN + TRAIN-CAL v1 sunt gata (Gemini, `f489d78`). Tiny RGB Detector intră în P0 în Săptămâna 2.
