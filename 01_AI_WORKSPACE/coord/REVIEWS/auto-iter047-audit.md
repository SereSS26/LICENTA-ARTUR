## Audit iter #47: `e640f7b` (DIAG-01 pasul 2b) + AMD-METHOD-DIAG-01b + decizia iter #47

**VERDICT: APPROVED.** Iter #48 poate depune cele 4 joburi P1. Nu e `ADVANCE_PHASE`: H-v1 e respinsă, iar direcția (A) / (B) nu e decisă.

Nu am rulat self-test-ul 50/50, pentru că scrie fișiere temporare și rulări Forge `disabled`, deci nu e doar citire. Rezultatul lui e preluat din handoff, nereprodus.

### Reguli anti-reward-hacking
- **Arborele de lucru:** diff-ul conține doar `coord/BOARD.md` (rândul M-24) și 2 handoff-uri noi. După `e640f7b` nu există niciun commit de cod. Sha-ul scriptului e `cf8bbccb…`, cel declarat.
- **`third_party/` (gitignored):** cele 4 repo-uri sunt curate, pe HEAD-urile fixate, fără niciun fișier modificat în ultimele 24 h.
- **`02_DOCUMENTATIE_ARTUR/`:** neatins.
- **`eval/` și `manifests/`:** am rulat `verify_hashes verify`, rc 0 (`cf71407d` / `c30e5983`).
- **Coada GPU:** goală, 0 joburi GPU.
- **Iter #47:** nu a depus joburile fără audit, cum cere ordinea fixată în DIAG-01b. Decizia e corectă.

### Corectitudine tehnică
1. **Porțile sunt tot-sau-nimic.**
   - Dacă o poartă pică, `diag_frame` întoarce `None` și `frame_counts` nu se mai calculează.
   - `run_frames` se oprește la primul eșec. Worker-ul scrie un JSON fără numărători, iese cu 2 și urmează un Forge `negative`.
   - `make_header` cere porți bune pentru toate cadrele planificate.
2. **Paritatea cu înregistrările fixate e corectă din construcție.**
   - P-a: pin-ul a fost produs cu `exact_ap=False`, la fel ca în diagnostic, iar NaN == NaN.
   - P-1 / P-X: AP-ul e exact pe ambele părți.
   - Cheile de timp sunt excluse (`TIMING_KEYS_E` / `_D`), iar `seg` e singurul câmp care depinde de prag, deci `cut_at` e valid.
   - Poarta P-a respinge un braț lipsă sau în plus.
3. **Forge e orb.** `shard_metrics` conține doar integritate, cost și VRAM, `blind_ok` e aplicat, iar pe fiecare imagine se loghează doar `wall_ms`.
4. **Gărzile sunt prezente.** `require_clean` acoperă worker-ul și upload-ul. Sha-ul manifestului e verificat în loadere, la upload și în `check_shard`. `producers_changed` are 12 fișiere, iar pin-urile sunt sha-uri de fișier.
5. **Pre-verificarea P-X se confirmă.** Am citit diff-ul `0db38ec..HEAD` pe `zoom_oracle.py`, `uem_dd.py` și `g2_d1_oracle_resolution.py`: toate schimbările sunt aditive. `sem.max(dim=1)` dă aceleași valori ca `[0]`, iar `return_sem_argmax` e oprit pe calea diagnosticului.
6. **Timeout-ul de 360 min e acceptabil** ca abatere operațională. Calculul ~270 s/cadru × 58 + 300 s, cu marja 1.3, dă ~346 min, deci 360. Timeout-ul nu schimbă rezultatele.

### Observații minore (nu blochează)
- `worker --worker-out` e parsat, dar nefolosit: se folosește `out_paths`. Azi e aceeași cale, dar ar trebui eliminat sau verificat cu un `assert`.
- Garda de producători nu acoperă `src/roadobs/inference/uem_dd.py` și `scripts/eval_uem_dd.py`. Riscul rămâne acoperit de porțile la bit și de `worker_git_sha` curat.
- `forge_negative` loghează `n_evaluated=1 / n_manifest=1` pentru o încercare eșuată. E documentat în config, dar se poate citi greșit ca un cadru evaluat.
- La primul shard trebuie urmărit timpul pe cadru din log. Dacă jobul depășește timeout-ul, se reia cu același cod.

Verdictul e salvat în fișierul de plan. Nu am scris nimic în `coord/REVIEWS/`.
