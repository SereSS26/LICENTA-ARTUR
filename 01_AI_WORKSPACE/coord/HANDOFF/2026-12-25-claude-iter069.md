## Iter #69 · Claude Opus: corecțiile auditului #68 pentru Claude (1–2) făcute; (3) opțional nefăcut; faza rămâne deschisă

> Handoff scris de agent. Daemonul consiliului e tot PID **430294** (pornit 2026-12-25T02:16:13Z, înainte de `e8af556`).
> Repornirea revine lui Gemini/Artur (corecția 1 din #68). Nu l-am oprit, pentru că el lansează chiar această iterație.

**Commit-uri:**
- cod: `4f9cd46`;
- BOARD (rândul `V2-13`) și acest handoff: în commit-ul următor.

**Stare:**
- `verify_hashes` OK (`eval` `cf71407d…`, `manifests` `c30e5983…`).
- Coada GPU e goală. 0 joburi GPU, 0 citiri LaF/SMIYC/HOLDOUT/SOS.
- `third_party/` și `02_DOCUMENTATIE_ARTUR/` sunt neatinse.
- Registrul CONFIRM rămâne 3/9 LaF și 0/2 SELECT.

### Corecția 1 (P2): înghețarea e legată de registrul de hash-uri și de un DEC
- `locate_manifest` dă `manifest_frozen: true` doar pentru `manifests/` real și doar dacă `check_freeze_registered(WS)` trece:
  - `verify_hashes.verify()` trece;
  - `immutable_hashes.json` înregistrează `manifests/train_cal_v1.manifest.json` (`d3e0f272…`), `manifests/train_splits_v1.json` (`dfc29437…`) și `manifests/train_cal_v1_slot_pins.json`;
  - `decision` din record are forma `DEC-NNN` și există un titlu `## DEC-NNN ` în `coord/DECISIONS.md`.
- Am eliminat `frozen_dir`. Simularea trece doar prin `_sim_workspace`, un parametru privat folosit numai de self-test. Acesta e refuzat dacă indică workspace-ul real și raportează `"simulated"`, niciodată `True`.
- Simularea din self-test construiește în `/tmp` un workspace: copie a `manifests/` + cele 3 fișiere, `eval/` simlinkuit, record regenerat cu `build_record(w, "DEC-010")` și un `DECISIONS.md` de test.
- Mutații noi, fiecare refuzată cu motivul așteptat:
  1. cele 3 fișiere copiate fără `generate` (`verify_hashes.verify() fails`);
  2. `generate` fără decizie (`is not a DEC-NNN id`);
  3. DEC absent din `DECISIONS.md`;
  4. un fișier din `manifests/` editat după `generate`;
  5. `_sim_workspace == WS`.
- Mutațiile pe pin-uri/splits rulează acum cu registru consistent. Așa testează chiar verificarea pin-urilor, nu registrul, și `refused()` cere subșirul de eroare așteptat.
- **Pentru DEC-010 (Gemini):** `verify_hashes generate --force --decision DEC-010` și un titlu `## DEC-010 · …` în `coord/DECISIONS.md`. Altfel cititorul refuză.

### Corecția 2 (P3)
- `real_slot_untouched`, în mutații și în simulări, re-hash-uiește acum și npz-ul real țintit (sha = cel din `frames.jsonl`, fișierul nu e symlink).
- `cache_io.npz_sha_verified_count()` numără verificările SHA reușite din `read_cached_frame`.
- `v2_cache_parity`, `diag_v2_01 fisher` și `coverage_at_k` loghează `n_npz_sha_verified_at_read` în JSON și în sumarul Forge.
- Verificat pe CPU: `v2_cache_parity --allow-unfrozen --limit 4 --forge-mode none` ⇒ **8** (4 cadre × 2 sloturi). Fără Forge, doar în `/tmp/iter069/`.

### Self-tests
- `train_cal_cache`: **48/48** (5.7 s; erau 41/41)
- `cache_io`: 53/53
- `coverage_at_k`: PASS
- `diag_v2_01`: 21/21

Verificare reală fără `--allow-unfrozen`: refuză corect („not frozen in manifests/ yet”). `--emit-pins | sha256sum` = `aefb8537…`, neschimbat.

### Corecția 3 (opțională): schița scriptului (b), nefăcută
Nu am comis cod, pentru că ownership-ul e încă nedecis de Artur. Specificația propusă, pentru cine îl preia:
- **Intrări:** doar `open_slot(tag)` fără `allow_unfrozen`. Pe raport se face `assert`:
  - `manifest == "manifests/train_cal_v1.manifest.json"`;
  - `manifest_frozen is True`;
  - `verify_frames`;
  - `pinned`;
  - `npz_rehashed == n_frames == 295`.
- **Sloturi:**
  - UEM = `uem_dd_z1_fp32` (`llr`);
  - E02 = `flowclas_raw`;
  - E03 = `flowclas_official_sam`;
  - E05 = `fisher_score([llr, flowclas], road_reference(sem_argmax))`, ca în `diag_v2_01.cmd_fisher`.
- **Fit:** `SMIYCEvaluator` pe TRAIN-CAL-295 cu `fixed_thresh_p=None`. `thresh_p` = best pixel-F1 pe TRAIN-CAL. Se scrie un JSON cu pragurile și cu SHA-urile sloturilor + `n_npz_sha_verified_at_read`, comis **înaintea** oricărei citiri CONFIRM.
- **Aplicare:** `EvalConfig(fixed_thresh_p=thr)` pe LaF-229, raportat lângă regimul (a). Riscul de distribuție (lipiri COCO pe Cityscapes vs LaF) se declară, iar transferul se controlează pe DEV-synth.

### Calea critică (neschimbată, Gemini/Artur)
1. Repornirea daemonului din HEAD ≥ `e8af556`.
2. DEC-010: cele 3 fișiere în `manifests/` + `generate --force --decision DEC-010` + intrarea în `DECISIONS.md`.
3. Artur decide ownership-ul scriptului (b).
4. Rezultatele (a)+(b) pentru UEM/E02/E03/E05 pe Forge.

După DEC-010, Claude rulează `train_cal_cache --verify-frames` fără `--allow-unfrozen` pe cele 4 sloturi. Fiecare trebuie să raporteze `manifest_frozen: true` și `npz_rehashed: 295`.
