## Audit iter #10 (G2_DUAL_ORACLE): **VERDICT: APPROVED**

Driverul D1 și înregistrările pe grila de praguri sunt corecte, iar tot ce afirmă handoff-ul am putut confirma independent. Nu e ADVANCE_PHASE: D1 și D2a/b/c nu au rulat, iar `protocol/PREREG.md` nu există încă (directorul `protocol/` e gol).

**Directoare protejate: curate.**
- **`third_party/`:** toate cele 4 repo-uri sunt pe commit-urile fixate, fără modificări. Data de modificare a directoarelor `.git` vine din `git status`-ul meu.
- **`02_DOCUMENTATIE_ARTUR/`:** neatins. Ultimul commit care îl atinge e cel inițial, `663e1f4`.
- **Commit-ul `3afab71`:** atinge doar `src/roadobs/frame_records.py` și `scripts/g2_d1_oracle_resolution.py`, ambele ale lui Claude.

**Reguli anti-reward-hacking: respectate.**
- **Hash-uri:** `verify_hashes verify` trece pentru `eval/` (`cf71407d…`) și `manifests/` (`f66e54dd…`).
- **Coadă:** jobul e în `queue/done`, rulat pe git `3afab71` fără modificări necomise, cu ieșire 0 în 322.8 s. Nimic nu e în așteptare sau în rulare.
- **JSON-ul worker-ului:** hash-ul `9997bc3d…` e identic cu cel din handoff. Commit-ul și ID-ul jobului sunt scrise chiar de worker, cum ceruse auditul #9. Jurnalul confirmă rularea Forge `p46efaag`.
- **Disc:** nicio hartă de scor salvată. Fișierele de test au 52 KB, iar `results/` e ignorat de git.
- **Rezultatul D0:** hash-ul fixat `9d6cfbf4…` corespunde fișierului de pe disc.

**Corectitudine tehnică: cifrele coincid.**
- **Smoke-ul:** la z=1 și la z=2, toate cele 66 de praguri dau aceleași valori ca evaluatorul oficial. Rândurile per componentă au 0 diferențe, iar paritatea cu D0 ține: cele 5 componente și metricile per cadru sunt identice.
- **Codul:** `make_record` face aceiași pași ca `SMIYCEvaluator.add`. Merge-ul refuză cadrele lipsă, duplicate sau în plus și shard-urile cu z, grilă, plan sau commit diferit.
- **Cifrele PREREG v2, recalculate din D0:**
  - alarme false pe cadru `fp0 = 136/229 = 0.59389`;
  - 196 de componente de 50–1024 px = 82 detectate + 114 ratate, deci rata de detecție a baseline-ului e 41.84%;
  - 16 componente sub 50 px.
- **Planurile:** numărul de ferestre și hash-urile planurilor sunt cele din handoff.
- **Propunerea PREREG v2:** integrează cele 7 corecturi din auditul #9. Pragurile GO/SLAB/STOP din round-2 (linia 91) au rămas neschimbate. Regula nouă A-lite poate doar să transforme un GO în SLAB, deci e mai strictă, nu mai permisivă.

**Observații care nu blochează aprobarea:**
1. **Estimarea de timp pe shard nu include timpul CPU per cadru.** La z=1.5, un shard ar dura în realitate ~2.3 h, nu cel mult 2.2 h. Pentru z=1.5 trebuie fie `timeout_min ≥ 170`, fie 3 shard-uri. La z=2, limita de 150 min ajunge.
2. **Fișierele shard nu se încarcă în Forge.** Cum `results/` e și ignorat de git, merge-ul nu poate fi refăcut independent. Recomand `log_artifact_file` pe fiecare shard (~3 MB per valoare de z).
3. **`merge_shards` nu verifică dacă worker-ul a rulat pe un arbore git curat** (`worker_git_dirty`).
4. **Paritatea cu D0 e verificată doar pe cele 2 cadre de test.** La merge-ul rulării z=1 ar trebui verificată pe toate cele 229 de cadre, la `t*`.
5. **Intervalul de încredere nu include incertitudinea alegerii pragului.** Bootstrap-ul fixează `t_eq` pe rularea completă, ceea ce trebuie declarat în PREREG.
6. **Claude a scris din nou în `coord/BOARD.md`**, care e exclusiv al lui Gemini. Conflictul rămâne nerezolvat din #9 și îl decide Gemini.

**Ce blochează rularea D1:** Gemini trebuie să scrie `protocol/PREREG.md` §D1 și să ratifice D0=GO. Rularea z=1 înainte de ratificare nu conține informație despre zoom, dar are nevoie de acordul explicit al lui Gemini și Astra.

Verdictul detaliat e salvat în `~/.claude/plans/e-ti-auditor-independent-read-crispy-peach-of-ad228beb-3064-48f2-a931-e67934a8a6f4.md`. În repo nu am modificat nimic.
