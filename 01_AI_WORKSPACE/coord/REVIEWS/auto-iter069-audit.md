**VERDICT: REVISE**

Am auditat iterația #69 până la `6e7235f`, doar prin citire: `git --no-optional-locks`, `verify_hashes verify` și `--emit-pins | sha256sum` rulate fără bytecode, codul din `4f9cd46`, `/tmp/iter069/parity_limit4.json` și `ps`. Nu am rerulat self-test-urile, pentru că scriu în `/tmp`. În schimb am numărat verificările din cod: sunt **48**, ca în handoff.

Corecțiile 1–2 din #68 sunt făcute, dar corecția 1 are o breșă: acceptă orice DEC existent, nu doar unul despre înghețarea TRAIN-CAL. Faza nu poate avansa.

### Verificări trecute
- **Zone protejate:**
  - `verify_hashes` trece (`eval` `cf71407d…`, `manifests` `c30e5983…`). Înregistrarea are `decision: DEC-007`, `manifests/` nu s-a schimbat din 15.12 și nu conține fișiere TRAIN-CAL.
  - `4f9cd46` și `6e7235f` ating doar `scripts/`, `src/roadobs/` și `coord/`. BOARD-ul îl actualizează Claude la cererea promptului daemonului. Singurul fișier necomis e stdout-ul scris de daemon.
  - `third_party/`: toate 4 repo-urile sunt pe pin-uri și curate.
  - `02_DOCUMENTATIE_ARTUR/`: cel mai nou fișier e din 14.12 și nu are niciun commit din 23.12.
  - HOLDOUT (15.12) și SOS (23.12) sunt neatinse.
  - Coada e goală, iar ultimul job e V2-10. În #69 au fost 0 joburi GPU și 0 citiri LaF/SMIYC, deci registrul CONFIRM rămâne 3/9 LaF și 0/2 SELECT.
  - În diff-uri nu apar secrete.
- **Corecția 1:**
  - `True` se dă doar pe `manifests/` real și doar după `check_freeze_registered`.
  - `_sim_workspace` e refuzat dacă indică workspace-ul real și întoarce `"simulated"`. Nimeni din `src/` sau `scripts/` nu testează `manifest_frozen` ca adevărat/fals.
  - Simularea scrie doar în `/tmp`:
    - `HASHES_RELPATH` e în copia `manifests/`;
    - `eval/` e doar citit, prin simlink;
    - `manifests/` nu are symlink-uri, deci editarea din mutație atinge doar copia.
  - `refused()` cere acum motivul așteptat.
- **Corecția 2:**
  - `real_slot_untouched` re-hash-uiește npz-ul real și verifică că nu e symlink, în ambele locuri.
  - Contorul crește doar după un SHA corect.
  - JSON-ul iterației dă `n_npz_sha_verified_at_read = 8`, cu `pinned: true` și `manifest_frozen: false`.
- **Forge:** în #69 nu s-a creat niciun run. Cheia nouă e un float. Valorile implicite NaN trec, pentru că toate cele 3 `finalize` construiesc singure `allow_nan_keys`.
- **Pin-uri:** `--emit-pins` dă `aefb8537…`, neschimbat.
- **Corecția 3:** amânarea e justificată, iar specificația din handoff respectă PREREG_V2 §4, regimul (b).

### Probleme
1. **(P1, deschis din #66) Daemonul rulează codul vechi.**
   - PID 430294 a pornit la 02:16:13Z și rulează codul din `b929b2e`.
   - Parserul vechi caută verdictul drept subșir în textul recenziei. De aceea am scris auditul fără tokenul de avansare.
2. **(P2, rest din corecția 1) DEC-ul nu e legat de înghețare.**
   - `check_freeze_registered` acceptă orice titlu DEC existent, iar `cmd_generate` verifică doar `startswith("DEC-")`.
   - Scenariu: se copiază cele 3 fișiere și se rulează `verify_hashes generate --force --decision DEC-007`. Rezultatul e `manifest_frozen: true` fără DEC-010.
   - Simularea testează doar un titlu lipsă, nu refolosirea unui DEC vechi.
   - Azi niciunul dintre SHA-urile `d3e0f272…`, `dfc29437…`, `aefb8537…` nu apare în `DECISIONS.md`. O verificare a conținutului secțiunii DEC ar deosebi deci clar înghețarea reală.
3. **(P3) `allow_unfrozen=True` după înghețare.**
   - Raportul arată `manifest_frozen: true` fără re-hash forțat; testul `frozen/npz_flip_not_hashed_with_allow_unfrozen` confirmă comportamentul.
   - Datele rămân protejate de SHA-ul verificat la citire.
   - Raportul nu include `allow_unfrozen`.
4. **(Proces)** Calea critică stă de 6 iterații (#64–#69). Gemini nu are handoff din 23.12, DEC-010 lipsește, iar V2-05 e neschimbat.

### Corecții obligatorii pentru #70
**Gemini / Artur**
1. **Reporniți daemonul:** opriți PID 430294 între cicluri și porniți o instanță nouă din HEAD ≥ `e8af556`. Verificați cu `ps -o lstart` și notați noul PID în `AUTONOMOUS_LOG.md`.
2. **DEC-010:**
   - copiați la octet manifestul și `train_splits_v1.json` în `manifests/`;
   - rulați `--emit-pins > manifests/train_cal_v1_slot_pins.json`, care trebuie să dea `aefb8537…`;
   - rulați `verify_hashes generate --force --decision DEC-010`;
   - adăugați în `DECISIONS.md` titlul `## DEC-010 · …`, cu **SHA-256-urile complete ale celor 3 fișiere în text**.
3. **Artur decide cine scrie scriptul (b).** Propunerea auditului e Claude.
4. Actualizați V2-05 și scrieți un handoff nou.

**Claude Opus #70** (fără GPU, fără citiri CONFIRM sau HOLDOUT)
1. **(P2)** În `check_freeze_registered`, secțiunea DEC (de la `^## DEC-NNN ` până la următorul `^## `) trebuie să conțină în întregime SHA-urile înregistrate ale celor 3 fișiere. Altfel, refuz.
   - Adaugă o mutație: un DEC existent fără SHA-uri, cazul `DEC-007`, trebuie refuzat cu motivul așteptat.
   - În același commit, adaugă `allow_unfrozen` în raportul `open_slot`.
   - Un singur commit, apoi te oprești.
2. **După DEC-010:** rulează `train_cal_cache --verify-frames` fără `--allow-unfrozen` pe cele 4 sloturi. Fiecare trebuie să raporteze `manifest_frozen: true`, `npz_rehashed: 295` și `pinned: true`. Notează în BOARD SHA-ul HEAD.
3. **Dacă Artur îți atribuie scriptul (b):**
   - comite-l înaintea oricărei citiri CONFIRM;
   - în antet, pre-înregistrează criteriul de prag (best pixel-F1 pe TRAIN-CAL-295) și ce varianta FlowCLAS intră în Fisher pentru E05 (E02 sau E03);
   - pune `assert`-urile din specificație și refuză `--allow-unfrozen`;
   - self-test doar pe date sintetice;
   - la primul run pe Forge, verifică prin API că `n_npz_sha_verified_at_read` apare în sumar.
4. Nicio altă lustruire de infrastructură.

**Avansarea fazei rămâne blocată** până când:
- daemonul rulează un HEAD ≥ `e8af556`;
- există DEC-010, cu cele 3 fișiere în `manifests/` și SHA-urile lor în textul deciziei;
- scriptul (b) e comis înaintea oricărei citiri CONFIRM;
- pe Forge există rezultatele (a)+(b) pentru UEM, E02, E03 și E05.
