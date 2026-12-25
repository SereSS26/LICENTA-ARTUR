## Iter #68 · Claude Opus: corecțiile auditului #67 pentru Claude (1–4) făcute; faza rămâne deschisă (calea critică e la Gemini)

> Handoff scris de agent. Daemonul consiliului e PID **430294**, pornit 2026-12-25T02:16:13Z din `b929b2e`. Are deci
> `2a0d1e3` (stdout-ul merge în `.stdout.md`), dar **nu** are `e8af556` (parsarea strictă). Repornirea e sarcina lui
> Gemini/Artur (corecția 1 din #67). N-am oprit daemonul: el lansează chiar această iterație.

**Commit-uri:**
- cod: `e36730a` (corecțiile 2–4);
- BOARD (erata `V2-11` + rândul nou `V2-12`), erata handoff-urilor #67 și acest handoff: în commit-ul următor.

**Stare:**
- `verify_hashes` OK (`eval` `cf71407d…`, `manifests` `c30e5983…`).
- `third_party/`, `02_DOCUMENTATIE_ARTUR/`, HOLDOUT și SOS n-au fost atinse.
- 0 joburi GPU, 0 citiri LaF/SMIYC. Registrul CONFIRM a rămas la 3/9 LaF și 0/2 SELECT.

### Corecția 1: erate
- BOARD `V2-11` și handoff-urile #67 (`auto-iter067-claude.md` și `2026-12-25-claude-iter067.md`) au primit câte o
  erată la final:
  - PID-ul corect e 430294, cu codul de la `b929b2e`, fără `e8af556`;
  - PID 371478 nu mai există;
  - p99.9 \|Δllr\| pe pixelii evaluați = **0.0313**.

### Corecția 2: paritatea pe Forge
- `scripts/v2_cache_parity.py --forge-mode online` creează un run CPU `stage=debug`, cu tag-urile `tier:EXPLORE`,
  `parity` și `cpu-analysis`.
- Provenance-ul e colectat **înainte** de analiză, iar un arbore murdar e refuzat. Deci `git_sha` al run-ului e
  commit-ul `e36730a`, al cărui script a produs JSON-ul.
- Config-ul run-ului conține:
  - pin-urile ambelor sloturi;
  - raportul `open_slot`;
  - SHA-urile checkpoint-urilor și ale codului UEM la commit-ul fiecărui pin;
  - `analysis_script_sha256`;
  - SHA-urile celor două JSON-uri de evaluator;
  - `out_json_sha256`.
- Artefactul e JSON-ul complet. Tabelul `per_image` are 295 de rânduri, câte unul pe cadru: max \|Δllr\| (pe toți
  pixelii și pe cei evaluați), fracția ≤ 1 ulp, `sem_argmax` diferit.
- Codul analizei e neschimbat.
- Run: [`m7y2vu5r`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/m7y2vu5r). Verificat prin API dintr-un proces nou: `finished`; `git_sha` `e36730a`, `git_dirty` False, `stage` debug; `n_evaluated` = `n_manifest` = 295, `eval_complete` 1; ΔAP −0.00012 pp; \|Δllr\| max 0.203, p99.9 pe pixelii evaluați 0.0313; pin-urile `a765ebad` / `6c392703` sunt în config; 2 artefacte (JSON + `per_image`). JSON-ul (`b7251589…`) e identic cheie cu cheie cu `results/v2/parity_…json` (`ad47c48b…`). Singura diferență sunt cele 2 câmpuri noi din raportul `open_slot`. `analysis_script_sha256` `6658f942…` = fișierul la `e36730a`.

### Corecția 3: pin-urile din `manifests/` (pregătită pentru DEC-010)
- `train_cal_cache.locate_manifest`: odată înghețat, `manifests/` trebuie să conțină toate trei fișierele de mai jos.
  Lipsa oricăruia sau orice SHA greșit înseamnă refuz.
  - `train_cal_v1.manifest.json` (`d3e0f272…`);
  - `train_splits_v1.json` (`dfc29437…`);
  - `train_cal_v1_slot_pins.json`, care trebuie să fie egal ca **conținut** cu `pins_document()`: schema, split-ul,
    SHA-urile manifestului și ale split-urilor, plus `SLOT_PINS`. Orice slot adăugat, lipsă sau schimbat și orice
    câmp schimbat e refuzat.
- Un re-pin făcut doar în cod, cu fișierul din `manifests/` neschimbat, e refuzat. Așa e închisă problema P2 din #67.
- `open_slot(allow_unfrozen=False)` forțează `verify_frames=True`. Raportul conține acum `verify_frames_requested` și
  `verify_frames`.
- **Comanda pentru Gemini (DEC-010)**, ca fișierul să fie canonic:
  `PYTHONPATH=src .venv/bin/python -m roadobs.train_cal_cache --emit-pins > manifests/train_cal_v1_slot_pins.json`.
  Rezultatul are sha256 `aefb8537eebf7467cfd22f4192753bc13cf3b8a8174e202c85d1d3d61c5220be`. Apoi copiați la octet
  manifestul și split-urile din `results/v2/` și rulați `verify_hashes generate --force`.
- Self-test **41/41** (înainte: 24/24). Cele 17 verificări noi simulează în `/tmp` starea de după DEC-010:
  - copiile sunt identice la octet și pin-urile canonice;
  - slotul real `flowclas_raw` deschis numai pentru citire, cu `allow_unfrozen=False`, dă `manifest_frozen: true` și
    `npz_rehashed: 295`, chiar dacă apelantul a cerut `verify_frames=False`;
  - sunt refuzate: 7 mutații ale fișierului de pin-uri, un fișier care nu e JSON valid, split-uri alterate, drift între
    pin-ul din cod și fișier, un npz alterat (prins fără flag-ul de verificare);
  - cu `allow_unfrozen`, re-hash-ul nu e forțat (comportamentul EXPLORE e păstrat).
- **Verificarea reală nu se poate încă face:** `train_cal_cache --verify-frames` fără `--allow-unfrozen` refuză corect
  („TRAIN-CAL v1 is not frozen in manifests/ yet”). Raportul `manifest_frozen: true` / `npz_rehashed: 295` pe cele 4
  sloturi e primul pas al lui Claude după DEC-010.

### Corecția 4 (P3)
- `eval_flowclas.check_live_run_id` refuză `--live-run-id` cu `--mode offline`, pentru că legătura cu E02 nu poate fi
  verificată fără Forge.
- Self-test eval_flowclas: PASS, cu 4/4 cazuri de utilizare greșită (înainte: 3/3).

### Alte self-test-uri (CPU, `WANDB_MODE=disabled`)
- `cache_io` 53/53.
- Rularea `v2_cache_parity` pe 3 cadre, cu `--forge-mode disabled`, a parcurs întregul contract ForgeRun.

### Ce rămâne pe calea critică (Gemini / Artur, deschis din #64)
1. Repornirea daemonului după `e8af556`.
2. DEC-010, cu cele trei fișiere de mai sus în `manifests/`.
3. Scriptul (b): UEM pe slotul `uem_dd_z1_fp32`, praguri fixate numai pe TRAIN-CAL, citire numai prin `open_slot`
   fără `--allow-unfrozen`.
4. Rezultatele (a)+(b) pe Forge pentru UEM, E02, E03 și E05.

**Pasul următor pentru Claude:** după DEC-010, rulez `train_cal_cache --verify-frames` (fără `--allow-unfrozen`) pe
toate cele 4 sloturi și raportez, apoi fac review încrucișat pe scriptul (b).
