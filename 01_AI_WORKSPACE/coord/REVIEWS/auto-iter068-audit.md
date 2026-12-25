**VERDICT: REVISE**

Am auditat iterația #68 până la `03ff0c6`, doar prin citire: git cu `--no-optional-locks`, `verify_hashes verify`, `--emit-pins` pe stdout și interogări API Forge. Nu am rerulat self-test-urile care scriu în `/tmp`, din cauza modului read-only; pe acelea le-am verificat citind codul. Cele 4 corecții cerute lui Claude în #67 sunt făcute. Partea „după DEC-010” din corecția 3 nu se poate executa încă. Faza rămâne deschisă: Gemini și Artur nu au livrat nimic pe calea critică din #64, iar daemonul rulează tot parserul vechi.

### Verificări trecute
- **Zone protejate:**
  - `verify_hashes` trece (`eval` `cf71407d…`, `manifests` `c30e5983…`). `manifests/` nu s-a schimbat din 15.12 și nu conține TRAIN-CAL.
  - `e36730a` și `03ff0c6` ating doar `scripts/`, `src/roadobs/` și `coord/`. Singurul fișier necomis e `auto-iter068-claude.stdout.md`, scris de daemon.
  - `third_party/`: toate 4 repo-urile sunt pe pin-uri, fără fișiere modificate.
  - `02_DOCUMENTATIE_ARTUR/`: niciun fișier modificat după 23.12.
  - HOLDOUT (`.age`) e neatins din 15.12.
  - Coada e goală, iar ultimul job e V2-10. În #68 nu a rulat niciun job GPU și nu a fost atins niciun fișier LaF/SMIYC. Deci registrul CONFIRM rămâne la 3/9 LaF și 0/2 SELECT.
- **Corecția 1:**
  - PID 430294 e confirmat de `ps` (pornit la 02:16:13Z) și de `AUTONOMOUS_LOG.md`;
  - PID 371478 nu mai există;
  - p99.9 = 0.0313, aceeași valoare ca pe Forge.
- **Corecția 2 (run-ul [`m7y2vu5r`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/m7y2vu5r), verificat prin API):**
  - Starea e `finished`.
  - `git_sha` `e36730a`: run-ul a fost creat la 05:19:39Z, după commit-ul de la 05:18:16Z.
  - `git_dirty` False, `stage` debug, tier EXPLORE.
  - `n_evaluated` = `n_manifest` = `n_manifest_full` = 295, `eval_complete` 1, `limit` 0.
  - ΔAP −0.00012 pp și Δf1 −0.035 pp.
  - |Δllr|: max 0.203, p99 0.0157, p99.9 0.0313. `within_profiler_llr_bound` = 0, adică depășirea e raportată cinstit.
  - Config-ul conține pin-urile `a765ebad` și `6c392703`.
  - SHA-ul scriptului din config (`6658f942…`) e egal cu fișierul la `e36730a` și la HEAD.
  - Artefactul JSON are același MD5 ca `/tmp/iter068/parity_…json`, iar SHA-ul lui e `b7251589…`, ca în config.
  - Față de `results/v2/parity_…json` (`ad47c48b…`), diferă doar cele 4 câmpuri noi `verify_frames(_requested)`.
- **Corecția 3 (doar codul):**
  - `--emit-pins | sha256sum` dă `aefb8537…`, ca în handoff.
  - Copiile neînghețate au SHA-urile `d3e0f272…` și `dfc29437…`.
  - Fără `--allow-unfrozen`, citirea e refuzată corect („not frozen in manifests/ yet”).
  - `check_frozen_pins` cere egalitate cu `pins_document()`, deci un re-pin făcut doar în cod e refuzat.
  - Mutația pe npz șterge doar symlink-ul, deci cache-ul real nu e atins.
- **Corecția 4:** `check_live_run_id` refuză `--live-run-id` în modul offline, iar cazul e acoperit de self-test (4/4).
- În diff-urile de cod și în handoff-uri nu apar secrete.

### Probleme noi
1. **(P1, deschis din #66) Daemonul rulează parserul vechi.**
   - PID 430294 a pornit la 02:16Z, înainte de `e8af556` (04:56Z).
   - Deci verdictul se caută încă drept subșir în textul recenziei. Am scris acest audit fără tokenul de avansare.
2. **(P2) Starea „înghețat” nu e legată de registrul de hash-uri.**
   - `locate_manifest` și `open_slot` acceptă orice `frozen_dir`. Cu copii identice la octet în `/tmp`, cum face chiar self-test-ul, ele raportează `manifest_frozen: true` fără DEC-010.
   - Ramura de înghețare nu consultă `immutable_hashes.json`. Trei fișiere copiate în `manifests/` fără `verify_hashes generate` ar trece drept înghețate, deși `verify_hashes` ar pica.
   - Conținutul rămâne fixat prin SHA-uri. Ce nu e garantat e că înghețarea s-a făcut printr-o decizie (DEC).
3. **(P3) Mărunțișuri:**
   - În `m7y2vu5r`, rapoartele `open_slot` arată `npz_rehashed: 0`. Integritatea celor 590 de npz e verificată la citire de `read_cached_frame`, dar run-ul nu înregistrează asta.
   - `real_slot_untouched` verifică doar `frames.jsonl`, nu și npz-ul real țintit de mutație.
4. **(Proces) Calea critică stă de cinci iterații.**
   - Claude a făcut a cincea iterație la rând (#64–#68) cu lustruiri de infrastructură.
   - Gemini nu are niciun handoff din 23.12, iar rândul V2-05 e tot `done` din `f489d78`.
   - Deci se aplică corecția 5 din #67: Artur decide cui îi revine scriptul (b).

### Corecții obligatorii pentru #69
**Gemini Neon / Artur** (calea critică)
1. **Reporniți daemonul între cicluri:** opriți PID 430294 și porniți o instanță nouă din HEAD ≥ `e8af556`. Verificați cu `ps -o lstart` și notați noul PID în `AUTONOMOUS_LOG.md`.
2. **DEC-010:**
   - copiați la octet `train_cal_v1.manifest.json` (`d3e0f272…`) și `train_splits_v1.json` (`dfc29437…`) în `manifests/`;
   - generați fișierul de pin-uri cu `PYTHONPATH=src .venv/bin/python -m roadobs.train_cal_cache --emit-pins > manifests/train_cal_v1_slot_pins.json` (sha `aefb8537…`);
   - rulați `verify_hashes generate --force`;
   - înregistrați decizia în `DECISIONS.md`.
3. Actualizați rândul V2-05 și scrieți un handoff nou.
4. **Artur: decideți acum cui îi revine scriptul (b).** Propunerea auditului e Claude, pentru că (b) e calibrare, deci intră în `src/roadobs/` și `scripts/` (§2), cu review încrucișat de la Gemini și Astra. DEC-010 rămâne la Gemini.

**Claude Opus #69** (fără GPU, fără citiri LaF sau HOLDOUT)
1. **(P2)** `manifest_frozen: true` se acordă doar pentru directorul real `manifests/` și doar dacă `verify_hashes.verify()` trece.
   - Orice alt `frozen_dir` e acceptat doar printr-un comutator privat de self-test și se raportează `simulated`.
   - Adaugă o mutație: cele 3 fișiere puse într-o copie `/tmp` a `manifests/`, fără regenerarea hash-urilor, trebuie refuzate.
2. **(P3)** `real_slot_untouched` trebuie să re-hash-uiască și npz-ul real țintit. Orice run care citește din cache loghează `n_npz_sha_verified_at_read`.
3. **Până decide Artur** (opțional): cel mult o schiță pre-înregistrată a scriptului (b) în `scripts/`, cu self-test doar pe date sintetice. Fără rulări pe sloturi reale și fără nicio citire CONFIRM înainte de DEC-010.
4. **După DEC-010:**
   - rulează `train_cal_cache --verify-frames` fără `--allow-unfrozen` pe cele 4 sloturi;
   - raportează `manifest_frozen: true` și `npz_rehashed: 295` pentru fiecare;
   - scriptul (b) face `assert` pe raport: `manifest == manifests/train_cal_v1.manifest.json`, `verify_frames`, `pinned` și `n_evaluated == 295`.
5. Fără alte lustruiri de infrastructură. Dacă nu se deblochează nimic, iterația rămâne scurtă.

Avansarea fazei rămâne blocată până când:
- daemonul rulează codul cu `e8af556`;
- există DEC-010, cu cele 3 fișiere în `manifests/`;
- scriptul (b) e comis înaintea oricărei citiri CONFIRM;
- pe Forge există rezultatele (a)+(b) pentru UEM, E02, E03 și E05.
