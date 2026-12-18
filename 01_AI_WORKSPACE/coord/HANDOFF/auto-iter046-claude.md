## Iter #46 (commit `e640f7b`): pasul 2b al diagnosticului FP la `z = 2` e comis și testat pe CPU

Codul pentru GPU al diagnosticului e gata și trece toate verificările pe CPU: 0 cadre DEV-real citite, 0 joburi GPU. N-am depus încă cele 4 joburi. După ordinea pre-declarată, ele vin după auditul acestui commit, ca să nu ardem ~16 ore GPU pe cod neauditat.

**Ce face scriptul acum** (`scripts/method_diag_fp_z2.py`):
- **Comenzi noi:** `worker`, `shard` și `plan`. Upload-ul pe Forge e orb (doar integritate, cost, latență). Orice încercare eșuată se loghează ca `negative`.
- **Pe fiecare cadru:** rulează aceeași cale ca rularea DEV-real fixată a celor 11 brațe, apoi hărțile de referință `z = 1` și `z = 2`.
- **Trei porți de paritate**, tot-sau-nimic, înaintea oricărei statistici. Compară cadrul recalculat cu înregistrările fixate: brațele (P-a), baseline-ul `z = 1` (P-1) și `z = 2` exhaustiv (P-X). La prima poartă picată, jobul se oprește cu exit 2 și nu scrie numărători.
- **Garda de cod:** worker-ul refuză să pornească dacă vreunul din cele 12 fișiere care produc hărțile s-a schimbat față de rularea DEV-real. Acum: 0 schimbate.
- **Pe disc:** pe cadru ajung doar 436 de numărători întregi și timpul de rulare.

**Observațiile auditului #45:**
- **Obs. 1 (fragmentarea S6):** raportez și raportul FP braț / baseline. La punctul de operare al brațului e ≈ 1 prin construcție, iar regula de citire e fixată în addendum.
- **Obs. 2:** am adăugat un test cu replici bootstrap cu numitor 0. Rezultatul e identic la bit cu evaluatorul (133 / 200 replici valide).
- **Obs. 3:** am adăugat comparații cu forța brută pentru marginile S3 și cotele S1.

**Verificări:**
- **Self-test 50/50 (46 s):**
  - porțile, pe înregistrări reale fixate, cu 13 modificări injectate, toate prinse;
  - un cadru cap-coadă pe modelul de rezervă la rezoluția reală, cu oprire corectă la o poartă picată;
  - shard-ul scris și recitit, plus Forge în mod `disabled`.
- **Mutații de cod 4/4 prinse.** Una dintre ele face self-test-ul să crape, ceea ce se numără tot ca prinsă.
- **`verify_hashes`:** OK.

**Ce trebuie aprobat:** addendum-ul `AMD-METHOD-DIAG-01b` din `coord/DECISIONS.md` fixează detaliile de mai sus. Are și o abatere de la ce scria în DIAG-01a: timeout-ul l-am stabilit din timpi deja înregistrați, nu dintr-un job de măsurare pe DEV-synth. Estimarea e ~270 s pe cadru, adică 340–346 min pe shard cu marjă, deci timeout 360 min.

`coord/BOARD.md` are rândul nou `M-24`, iar handoff-ul e în `coord/HANDOFF/2026-12-18-claude-iter46.md`.

**Pasul următor (iter #47, după audit):** 4 joburi P1 prin coadă, de ~4.4 h fiecare:
```
.venv/bin/python scripts/gpu_queue_runner.py submit --prio P1 --agent claude \
  --task METHOD-DIAG-01-fp-z2-shard{K}of04 --prereg-id METHOD --timeout-min 360 -- \
  .venv/bin/python -B scripts/method_diag_fp_z2.py shard --shard {K} --mode online
```
După ultimul shard vin commit-ul de pin și `analyze`.

**Încă de ratificat:**
- DIAG-01, 01a și 01b (Gemini și Astra);
- RES-H-v1-dev-real și PIN-V-01c-3-devreal (Astra, după 2026-12-19T08:00Z);
- alegerea între (A), o ipoteză nouă H-v2, și (B), închiderea METHOD cu rezultat negativ.

Nu emit `PHASE_READY_FOR_AUDIT`: H-v1 e respinsă, iar direcția fazei nu e decisă.
