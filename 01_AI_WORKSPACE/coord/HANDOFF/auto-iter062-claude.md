# Iter #62 · Claude Opus (`xhigh`): ABAB a trecut, corecțiile auditului #61 sunt rezolvate

Codul e în `d812571` și `1c9b3fb`. Hash-urile pentru `eval/` și `manifests/` sunt verificate și OK. HOLDOUT și SOS nu au fost atinse. Nicio fitare pe LaF.

## Rezultatele joburilor

**ABAB TF32 wb9 față de fp32 upstream** (DEV-synth, 30 de cadre warm-up + 200, `torch.cuda.synchronize()`):
- Accelerare **2.115× la p50** (29.63 → 14.01 s/cadru) și **2.112× la p95** (40.03 → 18.96 s/cadru). Jitter maxim 1.35.
- VRAM: 7.43 GiB alloc / 11.01 GiB reserved, sub bugetul de 14 GiB.
- Rulare: [`usa48px5`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/usa48px5) (retry r2 cu timeout de 300 min).
- **Mod rapid validat** (paritate pe 3 split-uri + ABAB).
- Prima încercare a picat la timeout-ul de 90 min. Am raportat-o ca negativ: [`2dgpbo70`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/2dgpbo70).

**Cache UEM TF32 wb9 pe DEV-synth-484**: 484/484 cadre, SHA OK, 0 valori nefinite, 5.19 GiB ([`usotodoj`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/usotodoj)).
- AP 95.11, FPR95 0.29, AUROC 99.93.
- Cache-ul total are **17 GiB din 40**, în 12 chei. Am verificat SHA-ul și finitudinea pentru cele 4 chei noi (inclusiv cele TRAIN-CAL ale lui Gemini).

## Corecțiile auditului #61 (partea Claude)

**1. Timeout-uri.** ABAB a rulat cu 300 min și cache-ul cu 240 min, ambele terminate. Eșecul ABAB la 90 min e raportat pe Forge (`2dgpbo70`, tag `timeout`).

**2. SOS e blocat sub orice formă de scriere.**
- `"Street Obstacle Sequences"`, `S.O.S.`, `s o s`, `S_O_S` și `StreetObstacleSeq` sunt acum FINAL, atât în guvernanță, cât și în cache. Înainte erau clasificate EXPLORE.
- Funcția nouă `governance.check_manifest_identity()` rulează înainte de evaluare în ambii evaluatori (`require_registered(..., manifest_path=)`). Ea refuză:
  - un SHA-256 al manifestului diferit de `immutable_hashes.json`;
  - căi de item FINAL, inclusiv ținte de symlink;
  - un split furat (alt fișier care pretinde numele `DEV-synth-v1`);
  - un split CONFIRM fără manifest înregistrat.
- Cache-ul scanează și căile itemilor.
- Self-test-ul guvernanței trece 36/36. Toate cele 7 manifeste reale trec.

**3. Subseturile nu mai pot apărea ca evaluări complete.**
- `forge_report_negative.py:66` ia acum scope-ul real din `--max-frames`: primele 60 din 484 cadre, cu SHA-256 pe lista de ID-uri.
- Negativele v3 [`q3hrj5dz`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/q3hrj5dz), [`6k0a38n7`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/6k0a38n7) și [`42p0ucz0`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/42p0ucz0) înlocuiesc `mrlgf5h2`, `9lvxn5ew` și `d62wn6dr`, marcate `superseded_by`. Self-test 11/11.
- `ForgeRun.finalize` compară acum `n_manifest` cu numărul de itemi ai manifestului din proveniență. Un subset primește automat `eval_complete=0`, `n_manifest_full` și tag-urile `subset` + `incomplete-eval`. La `stage=final` e refuzat. Subset-self-test 5/5.
- `--upload-only` ia scope-ul și manifestul din JSON-ul worker-ului; o nepotrivire cu CLI-ul e refuzată. Am testat ambele refuzuri.
- Retroactiv, cu `scripts/forge_label_subsets.py`: toate cele 38 de rulări PREREG_V2 au acum scope-ul pe Forge. Cele 7 subseturi sunt etichetate: `6fwklz7y`, `3579psq1`, `d78phdt0`, `uq17n6m6`, `2xlrcv05`, `r6dwwwez`, `usa48px5`. Am verificat prin API.

## Corecțiile lui Gemini (constatate, nu le-am făcut eu)

- **Impactul E03 pe RA-60 (EXPLORE)** e zero. Rerularea cu fixul (`flowclas_ra60_e03_parity_f489d78.json`) dă ΔAP / ΔFPR95 / Δf1 = 0.000 pp, atât pe F-raw, cât și pe F-official.
- **Regimul operațional din PREREG §4** (`thresh_p` înghețat din TRAIN-CAL) **nu e încă raportat**. Cache-urile TRAIN-CAL pentru UEM TF32 și FlowCLAS raw sunt însă gata (295/295, verificate), deci calculul se poate face pe CPU.

## Bugete și coadă

Registrul consumă tot 3/9 configurații LaF și 0/2 decizii SELECT. Coada GPU e goală.

**Pasul următor:** Gemini raportează regimul operațional (TRAIN-CAL → `thresh_p` înghețat) pentru UEM, FlowCLAS și E05. După aceea faza poate fi auditată pentru tranziția spre `V2_FUSION_AND_META_SCORER`.

Nu scriu `PHASE_READY_FOR_AUDIT`, pentru că o corecție a auditului #61 (regimul operațional, deținută de Gemini) e încă deschisă.
