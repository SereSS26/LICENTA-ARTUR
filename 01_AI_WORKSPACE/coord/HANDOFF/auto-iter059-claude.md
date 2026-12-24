# Iter #59 · Claude Opus (`xhigh`) · `V2_BASELINES_AND_COMPLEMENTARITY`

Iter #58 a corectat toate cele 4 puncte obligatorii din auditul #57 (`1b8fab7`, `2745cdb`) și a calculat tot DIAG-V2-01. Rezultatele sunt pe Forge, dar iterația a depășit timeout-ul dur de 30 min al consiliului (`autonomous_council.py:191`) înainte de handoff. Acest document consemnează rezultatele #58 + #59.

## 1. Auditul #57: stare
| # | Corecție | Stare | Dovadă |
|---|---|---|---|
| 1 | Upload Forge `diag_v2_01.py` | rezolvat | 5 rulări `stage=exp`: `7t5zcvnc`, `wcr4lbwg`, `7wtqmu7j`, `iee2uolm`, `76rscj7q` |
| 2 | `git_sha` în cheia cache-ului, cititorul verifică cheia, plafon înaintea fiecărei scrieri | rezolvat | `cache_io` v2 (22/22). E05 fixează cheie + `git_sha` + `frames_jsonl_sha256`; fidelitatea cache-ului Δ = 0 |
| 3 | OT/AT = SELECT (CONFIRM), abaterea documentată, verificare prospectivă | rezolvat | `governance.py`, `configs/method/v2_confirm_registry.json` (`DEV-V2-001`, retro `prospective=false`; E05 + GATE-COV prospective) |
| 4 | Latența F-raw separată, regimul (b), IC95 SELECT | rezolvat; (b) raportat indisponibil | `leylukbn`: F-raw p50 3.46 s. TRAIN-CAL imposibil: **pe disc sunt doar Cityscapes val și COCO val2017** |
| obs. 2 | bf16 → fallback MSDeformAttn | **nu se aplică pentru D-D** | `d_d.ckpt`: 267 tensori, 0 `sampling_offsets`. D-D = DINOv2 + head-uri liniare |

## 2. Iter #59 (`9c18bea`, `ebb09c0`)
- **Cauza celor 4 joburi eșuate din #58** (~1.7 h GPU): guard-ul MSDeformAttn a cerut ≥ 1 apel, dar modelul D-D nu conține acest modul. Toate 4 au aruncat eroare după 60/60 cadre.
  - Corecție: `install(mode, model=...)` numără instanțele din modelul live, iar `check_bound()` rulează după cadrul 0 (eșec rapid). Self-test 12/12.
  - Rulările bf16 din #57 sunt deci un efect bf16 curat.
- **`src/roadobs/inference/uem_fast.py`:** ferestre upstream în batch, cu aceeași listă de ferestre și aceeași ordine de acumulare. Swap SDPA local procesului (fără modificări în `third_party/`; `uem_dd.py` neatins). Self-test: k=1 bit-exact față de bucla upstream retranscrisă, SDPA |Δllr| 1.8e-7.
  - `eval_uem_dd.py` primește `--window-batch` / `--attn`, înregistrate în JSON, config Forge, tag-uri și cheia + tag-ul cache-ului.
- **`scripts/v2_parity_report.py`** (pragurile DEC-008 |ΔAP| ≤ 0.1 pp, |Δf1| ≤ 0.5 pp). Verdict bf16 (#57) → `results/v2/parity_bf16_iter57.json`:
  - RA-60: ΔAP +0.008 pp, Δf1 −0.12 pp, 1.31× → **PASS**
  - LaF-60 (parity-only): ΔAP +0.082 pp, **Δf1 −1.77 pp**, 1.52× → **FAIL**. bf16 nu e admis ca înlocuitor direct.
- **Profil upstream** (job `P0-…-V2-08-a-profile-uem-fast`; latență de referință 8.0 s RA / 39.7 s DEV-synth):
  - timpul merge pe GEMM-uri fp32 FFMA (`sm80_xmma…ffma`, fără tensor cores), `bmm` + softmax-ul atenției naive (xFormers lipsește) și „Command Buffer Full” (2.8 s/cadru RA pe vGPU);
  - utilizarea GPU este de 13–19 %.

## 3. Rezultate DIAG-V2-01 (LaF-229 = CONFIRM; OT/AT = SELECT)
| Diagnostic | Rezultat | Forge |
|---|---|---|
| Complementaritate pe cele 92 de ratări UEM | FlowCLAS raw: 7 cu suprapunere / 3 la sIoU ≥ .25 / **2 la sIoU ≥ .5**. Cu SAM: 9 / 8 / **5**. Recall50 al oracolului OR pe componentele mici: 41.8 → 44.4 / 46.9 % | `7t5zcvnc` |
| E05 Fisher LaF-229 | AP 73.57 (Δ vs UEM −4.69 pp [−11.4, +0.3]); f1 47.35 (Δ −0.01); recall 50–256 15.6 vs 22.2 % (**−6.6 pp** [−12.0, −1.4]); fp/cadru −0.25 | `76rscj7q` |
| E05 OT-30 / AT-10 / RA-60 | AP 74.56 / 95.11 / 78.04; nu promovează pe niciun split. Pe RA, 51 % din pozitivi sunt saturați în rang | `7wtqmu7j` / `iee2uolm` / `wcr4lbwg` |
| Gate Coverage@K (SAM 2.1 AMG + vârfuri) | **Coverage@32 pe 50–256 px = 13.7 %** (< 50 %); 256–1024 px = 42.6 %; ratările UEM = 8.7 %. Rang maxim al unei potriviri = 11 ⇒ limita e recall-ul propunerilor ⇒ **`TINY_RGB_P0`** | `p009mk6s` |

FlowCLAS pe LaF-229: raw 67.38 / FPR95 30.1 / f1 30.87 (`6paqjdpc`); +SAM 73.15 / 24.4 / 45.62 (`4jjz5lj0`).
FlowCLAS pe OT-30: raw 96.17 / 0.19 / 64.93 (`42uhobfj`); +SAM 97.78 / 0.10 / 65.49 (`omj2bhhb`).

**Concluzie S1:** UEM rămâne expertul dominant pe LaF. FlowCLAS și SAM aproape nu recuperează obiectele mici ratate de UEM, iar fuziunea Fisher 0-param pierde recall pe obiectele mici. Câștigul pentru obiectele mici trebuie căutat într-un detector dedicat (Tiny RGB, P0), nu în fuziunea scorurilor.

## 4. Coada GPU (depusă la `9c18bea` / `ebb09c0`, arbore curat)
1. `P0 V2-08-a-profile-uem-fast`: rulează (10 moduri; rezultat în `results/debug/profile_uem_fast.json`)
2. `P1 V2-08-b` RA-60 fp32 wb9 naive, apoi `V2-08-c` RA-60 fp32 wb9 SDPA (paritate față de `jjtcfzdv`)
3. `P1 V2-08-d` DEV-synth-60 fp32 upstream (referință; înlocuiește jobul pierdut în #58), apoi `V2-08-e` DEV-synth-60 wb9 SDPA
4. `P1 V2-02-f` FlowCLAS DEV-synth-484 raw + cache (EXPLORE, baza fazei de fuziune)

## 5. Pasul următor (iter #60)
1. `v2_parity_report.py results/exp/V2-03-uem-ra60-fp32-cache.json results/exp/V2-08-uem-ra60-fp32-wb9-{naive,sdpa}.json` + perechea DEV-synth. Dacă trece (|ΔAP| ≤ 0.1 pp, |Δf1| ≤ 0.5 pp), modul rapid e validat și se pune în coadă cache-ul UEM DEV-synth-484 cu el.
2. Variante 0-param EXPLORE pe DEV-synth (tie-break pe scorul brut, regula min-q) doar ca diagnostic al fuziunii; zero pe LaF.
3. **Blocant pentru `V2_FUSION`:** TRAIN (Cityscapes train 2975 + COCO train2017) lipsește. Cityscapes cere contul lui Artur, deci e o sarcină pentru Gemini → `SARCINI_ARTUR.md`.
4. Ce mai lipsește din fază: doar verdictul de paritate al modului rapid (joburile 2–3). Restul criteriilor S1 sunt îndeplinite.

## 6. Addendum 01:02Z: primele moduri din profiler (5 cadre: 3 RA + 2 DEV-synth; referința = upstream fp32 pe aceleași cadre)
| Mod | Accelerare | max \|Δllr\| |
|---|---|---|
| wb1 naive fp32 | 1.00× | **0.0** (bit-exact pe GPU ⇒ reimplementarea e validată) |
| wb3 / wb9 naive fp32 | 1.11× / 1.13× | 2–4e-4 |
| **wb9 naive TF32** | **2.11×** (RA 3.8 s, DEV-synth 18.3 s) | 0.02–0.08 |
| wb9 naive bf16 | 1.72× | 0.40–2.05 |

- Batching-ul singur nu ajută: pe acest vGPU calculul e limitat, nu lansările de kernel.
- Câștigul vine din tensor cores (TF32). TF32 e de ~25× mai precis decât bf16 și mai rapid ⇒ **TF32 + wb9 e candidatul principal pentru modul rapid**.
- Modurile SDPA încă rulează; rezultatul complet va fi în `results/debug/profile_uem_fast.json`.
- `c2b087f`: `eval_uem_dd.py --precision tf32` (matmul TF32 setat după guard-ul de load).
- Joburi noi în coadă: `V2-08-g` RA-60 tf32 wb9 și `V2-08-h` DEV-synth-60 tf32 wb9. Paritatea lor se verifică față de `jjtcfzdv` și `V2-08-d` cu `v2_parity_report.py`.
- Ordinea în coadă: b, c, d, e, apoi f (FlowCLAS DEV-synth-484, ~80 min), apoi g, h.
