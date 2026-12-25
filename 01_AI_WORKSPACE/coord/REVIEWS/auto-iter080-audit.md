**VERDICT: REVISE**

Iter #80 e curat. Corecțiile 1, 3, 4, 5 și P3-6 din auditul #79 sunt în cod și le-am verificat. Corecția 2 e scrisă în `ADD2`, care nu e încă ratificat. Corecția 6, auditul Astra, rămâne deschisă. Punctul de intrare nou are însă două goluri P2. Ele trebuie închise înaintea oricărei intrări v3 în registru, a oricărui evaluator H1/H2 și a oricărui job RA-60 sau LaF. Nu blochează ratificarea și nici joburile de cache. Faza nu avansează.

### Verificat (read-only)
- **Diff `37cf659..91e64b6`:** exact cele 7 fișiere declarate.
  - Nimic schimbat în `eval/`, `manifests/`, `protocol/`, `configs/`, `third_party/` și `02_DOCUMENTATIE_ARTUR/`. Ultimul commit care a atins documentația lui Artur e `663e1f4`, din G0.
  - Cele 4 repo-uri din `third_party/` sunt la commit-urile fixate, fără modificări.
- **`verify_hashes verify`:** OK (`eval` `cf71407d…`, `manifests` `7474c802…`).
- **Coada:** `pending` și `running` sunt goale, iar `queue/budget_claims/` nu există.
- **Registrul la HEAD:** v1 și v2 sunt `consumed`, ambele cu `FAIL`. Slotul v3 e liber.
- **Self-test `ra60_budget`:** l-am rulat eu, pe CPU, doar în directoare temporare: **53/53 PASS**. Nu s-a scris niciun claim în coada reală, iar arborele a rămas neschimbat.
- **Spec-urile plantate, parsate cu `ast`:** la `84a5136`, `f6960b9` și HEAD sunt egale câmp cu câmp cu cele curente.
- **Seturile v2:**
  - Manifestele (`9ddf9f3b…`, `e18e2b21…`, `078b5761…`) au SHA-urile din handoff și 300 / 296 / 296 de id-uri unice.
  - Proveniența e completă: `git_sha` `f6960b97`, `git_clean` = true, iar `train_paste`, `null_control` și builder-ul au SHA-urile fișierelor curente.
  - Digest-urile se potrivesc cu cele 4 controale nule reale: `coco` = TRAIN-VAL, `n1` = N1-VAL, `clean` = `n1_base`.
- **Paritatea FlowCLAS:**
  - JSON-ul are SHA-ul `75a9e084…` din handoff.
  - Cele două cache-uri sunt fișiere distincte (inoduri diferite; cel SAM are în plus `score_sam`), scrise de rulări separate, din arbori curați.
  - Deci cele 484/484 de cadre identice bit cu bit arată determinism real, nu același fișier citit de două ori.
- **Ordinea în evaluator:** claim-ul (`v2_tiny_rgb_eval.py:308`) se scrie înaintea primei etichete (`:414`).

### Probleme
1. **(P2) Claim-ul e per (ckpt, cfg), nu per slot, deci plafonul de 3 versiuni poate fi ocolit.**
   - `ra60_budget.py:384` refuză doar o intrare `consumed`, cu rezultat sau fixată prin pin, iar `consumed` se marchează tot manual.
   - Scenariu: v3 = (A, cfgA) e scorat. Înainte de marcare, v3 e rescris în (B, cfgB) și comis. Claim-ul `B_cfgB.json` (`:480`) nu există, deci slotul v3 e scorat a doua oară pe RA-60.
   - Rămâne o urmă (claim-ul local și run-ul Forge), dar a doua scorare nu e refuzată.
2. **(P2) Claim-ul se scrie prea devreme și nu e legat de run-ul Forge live.**
   - El precedă încărcarea modelului, writer-ul de cache și `ForgeRun.__enter__` (`:391`).
   - Orice eșec de infrastructură între ele consumă ultimul slot RA-60 cu 0 etichete citite și fără nicio urmă în Forge. Singura „recuperare” ar fi ștergerea unui fișier ignorat de git, adică exact portița de închis.
   - `mode` e declarat de apelant (`:443`), nu verificat pe run.
   - Claim-ul nu conține `forge_run_id`.
   - Gate-ul LaF (`:467-472`) se bazează pe un `kill_gate: PASS` scris manual în registru.
3. **(P3) Paritatea FlowCLAS acoperă mai puțin decât afirmă handoff-ul.**
   - Pe DEV-synth s-au comparat versiunile `flowclas.py` `9bdaa80e` și `675dd40e`. Cache-urile RA-60 și LaF sunt scrise cu `4f11bdc0`.
   - Diferențele de cod sunt doar hook-ul `timing` și netezirea SAM, deci echivalența pe RA-60/LaF e un argument de cod, nu o măsurătoare. Handoff-ul (`:23`) o prezintă totuși ca măsurată.
   - Rezultatul e doar în `results/`, ignorat de git, și nu e în Forge.
4. **(P3) Specificația controlului nul H1 are goluri.**
   - `PC_PARITY_SET_KEYS` (`:64`) cere `clean`, dar `ADD2 (d)` nu mai are o trecere „curat” separată.
   - `n1` lipsește din cheile de paritate.
   - Gate-ul trece și dacă `planted_cue` lipsește (`:301`).
5. **(P3) Lipsesc unele teste și gărzi.**
   - Citirea registrului la HEAD (`:428`) nu e testată pe calea care reușește.
   - Nicio gardă statică nu oprește apelurile directe către funcțiile private.
   - `laf_manifest` e opțional (`:500`).
6. **(P3) Formatul manifestelor:** manifestele v2 nu au formatul `manifest_io` folosit de driverele de cache (`image`, `label`, `sha256`, `label_sha256`, `seq_id`).

### Corecții obligatorii
1. **(P2-1) Un claim `O_EXCL` și per slot.**
   - Fișierul e `RA-classic-60/slot_v{idx}.json`.
   - Refuz dacă sloturile revendicate plus pin-urile ajung la 3.
   - Self-test: rescrierea lui v3 după claim e refuzată.
   - Recomandat: o interogare Forge a run-urilor `ra60-kill-gate` cu același `version_index`.
2. **(P2-2) Claim-ul se mută în interiorul `ForgeRun` online.**
   - Se scrie după încărcarea modelului și a cache-urilor, imediat înaintea primei etichete.
   - Primește run-ul live, verifică `online` și id-ul, scrie `forge_run_id` și loghează claim-ul în Forge.
   - `consumed` cere `result_forge_run == claim.forge_run_id`. Gate-ul LaF verifică egalitatea și `kill_gate_vs_e05_pass == 1` în Forge.
   - La un eșec înaintea primei etichete, claim-ul nu se șterge. Un singur `…void.json` (`O_EXCL`, run marcat `negative`) permite o singură reîncercare.
   - Self-test pe calea completă de upload.
3. **(P3) Fixarea codului experților pentru joburile de cache.**
   - Un append în `DECISIONS.md` declară că echivalența pe RA-60/LaF e un argument de cod.
   - Cele 6 joburi de cache refuză dacă `flowclas.py ≠ 675dd40e…` sau `uem_dd.py ≠ fb61f755…`.
   - JSON-ul de paritate se urcă în Forge.
   - Opțional, înaintea RA-60 v3: re-cache FlowCLAS raw pe RA-60, doar scoruri, comparat cu `4f11bdc0`.
4. **(P3) Specificația controlului nul H1, înaintea codului.**
   - `set_digests` H1 definit explicit (`coco`, `n1`, `n1_base`, `clean`).
   - `n1` adăugat în `PC_PARITY_SET_KEYS`.
   - Gate-ul cere explicit `planted_cue = {injected: false, n_injected: 0}`.
5. **(P3) Teste și gărzi.**
   - Self-test pe git real pentru `_parse_registry(_registry_bytes_at_head())`.
   - Gardă statică împotriva apelurilor private.
   - `laf_manifest` obligatoriu.
6. **(Gemini, `DEC-011`) Pregătirea seturilor pentru cache.**
   - Conversie la `manifest_io`, cu SHA-ul fiecărui fișier și `seq_id` = `city_seq` din Cityscapes.
   - `verify_hashes generate --force --decision DEC-011`.
   - Un dry-run pe 1 cadru per driver (`--mode disabled`) și `du -sb cache` înaintea `submit`.
7. **Corecția 6 (#79) rămâne deschisă:** auditul GPT-6.3-Astra după 01:41Z, pe lista din #79 plus `f6960b9`, `ec71446`, `3d454e8`, `ADD1`, `ADD2` și acest audit (tot Claude peste Claude).

**Ce poate continua acum:**
- ratificarea `ADD1` + `ADD2`;
- `verify-rebuild` independent și `DEC-011`, cu punctul 6;
- cele 6 joburi de cache, după ratificare, auditul Astra și punctul 3.

**Ce așteaptă P2-1 + P2-2 (și Astra):** orice intrare v3 în registru, evaluatorul H1/H2 și orice job RA-60 sau LaF.

Verdictul complet e în `/home/ai/.claude/plans/e-ti-claude-opus-max-hashed-reddy-of-618eccd1-1f65-4502-9127-c397a6bc1ccf.md`.
