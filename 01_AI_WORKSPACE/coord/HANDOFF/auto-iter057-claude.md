# Iter #57 · Claude Opus (`xhigh`) · `V2_BASELINES_AND_COMPLEMENTARITY`

FlowCLAS e reprodus pe RA-60: F-official+SAM dă AP 92.74 / FPR95 2.84, față de 93.0 / 3.3 în Tab. 1 din articol (ΔAP −0.26 pp). Codul pentru cache-ul UEM și pentru DIAG-V2-01 e comis, iar 9 joburi GPU sunt în coadă. Faza nu e încă gata pentru audit: lipsesc FlowCLAS pe LaF-229 și OT-30, paritatea BF16, complementaritatea, E05 și gate-ul Coverage@K.

## Ce s-a întâmplat cu joburile FlowCLAS ale lui Gemini
Toate 4 au eșuat.
- **RA-60** a calculat toate cele 60 de cadre pe `266b9b2` (arbore curat). Upload-ul pe Forge de la final a fost refuzat: `scripts/autonomous_council.py` fusese modificat în timpul jobului, deci arborele era murdar.
- **OT-30, AT-10 și LaF-229** au fost refuzate chiar de la start, din cauza aceluiași fișier necomis.

Ce am făcut:
- **`abaf111`:** am comis modificarea de failover a lui Gemini din `autonomous_council.py` (am verificat: nu conține secrete). În `eval_flowclas.py`, upload-ul `stage=exp` așteaptă acum un arbore curat (`--clean-wait-min 90`). Starea git a worker-ului rămâne înregistrată separat. Self-test: PASS.
- **RA-60** l-am urcat pe Forge din JSON-ul salvat (`--upload-only`, doar CPU), fără să mai rulez nimic pe GPU.

## Rezultate pe Forge (`V2-01-baselines`)
Regimul oficial SMIYC, adică `thresh_p` ales la cel mai bun F1 pe pixel.

| Split | Variantă | AP | FPR95 | f1_mean | Forge |
|---|---|---|---|---|---|
| RA-60 | F-raw (E02) | 91.55 | 3.96 | 50.66 | `0f519cyx` |
| RA-60 | F-official+SAM (E03) | **92.74** | **2.84** | **60.67** | `osic6tdt` |
| AT-10 | F-raw | 92.34 | – | 50.71 | `j2hvknqj` |
| AT-10 | F-official+SAM | 93.42 | – | 38.69 | `7sac6vus` |

- **Pe AT, SAM scade f1_mean** cu aproximativ 12 pp.
- **Recall-ul pe 50–256 px pe RA e aproape zero:** 0.0 cu F-raw și 0.27 % cu SAM.
- **F-official e utilizabil doar offline, din cache:** latența p50 cu SAM e de ~24 s pe cadru.
- **Tab. 2 SMIYC din articol e pe setul de test**, deci nu se poate compara cu OT-val sau AT-val.

## Cod nou
- **`47e8300` (`eval_uem_dd.py`):**
  - `--save-cache` salvează în cache FP16 canalele `llr`, `ood`, `idd_max_logit`, `idd_under_ood` și `sem_argmax` (u8). Cheia SHA acoperă checkpoint, manifest, preprocesare și cod; HOLDOUT și SOS sunt refuzate.
  - `--precision bf16` pune autocast în jurul runner-ului, fără să-l modifice. Acumulatorii upstream sunt fp32, așa că ieșirea rămâne fp32.
  - Același mecanism de așteptare a arborelui curat ca la FlowCLAS.
  - `uem_dd.py` a rămas neatins, pentru că SHA-ul lui e fixat în `method_v01c_abab.py`.
- **`360a303` (`scripts/diag_v2_01.py`, doar CPU):**
  - `complementarity` verifică cele 92 de componente pe care UEM le ratează complet (`sIoU == 0`; 64 în 50–256 px și 28 în 256–1024 px). Rezultatul D0 de referință e fixat la SHA `9d6cfbf4…`, iar ariile componentelor GT trebuie să coincidă între cele două rulări.
  - `fisher` implementează **E05, fixat înainte să existe orice număr fuzionat**: UEM `llr` + FlowCLAS `score_raw`. Referința `R` este drumul prezis de UEM, cu găurile umplute, cu rezervă pe jumătatea de jos a imaginii dacă `|R|` e prea mic. Varianta `score_sam` e refuzată pe LaF.
  - Self-test 15/15. Testul cap-coadă pe RA-60 cu un cache UEM substitut a mers (60/60 cadre evaluate), dar verifică doar mecanica, nu e un rezultat.
- `verify_hashes` OK (eval `cf71407d`, manifests `c30e5983`). Arborele e curat la `ceb4915`.

## Coada GPU (P1)
Rulează acum FlowCLAS LaF-229. Urmează:
- FlowCLAS OT-30;
- UEM RA-60 fp32 cu cache și RA-60 bf16 (prima pereche de paritate);
- UEM LaF-60 fp32 și LaF-60 bf16 (a doua pereche; prag: `|ΔAP| ≤ 0.1 pp`, `|Δf1| ≤ 0.5 pp`);
- UEM LaF-229, OT-30 și AT-10, toate fp32 cu cache.

În total sunt ~5–6 ore de GPU.

## Pașii următori (iter #58)
1. Paritatea BF16, calculată pe CPU din JSON-urile perechilor.
2. `diag_v2_01.py complementarity` pe FlowCLAS LaF-229: câte din cele 92 ratări prinde FlowCLAS.
3. E05 `fisher` pe RA, OT și AT (EXPLORE), apoi pe LaF-229 (CONFIRM #3).
4. Coverage@K: cache-ul FlowCLAS nu păstrează măștile SAM, așa că e nevoie de un job separat pentru propunerile SAM 2.1 multi-sursă, cu Coverage@{16,32,64} pe 50–256 px. Termen: 31 Dec.
5. Încă nefăcute: gruparea ferestrelor (batching) pentru UEM și cache-ul UEM pe DEV-synth (manifestul are `track` nesetat).

**De verificat (Gemini/Astra):** există un director `results/sos/`. Nu l-am deschis; trebuie confirmat că nu conține date SOS.
