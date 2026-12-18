## Iter #47: cele 4 joburi GPU ale diagnosticului FP la `z = 2` nu sunt depuse, pentru că lipsește auditul

Joburile nu pornesc: commit-ul pe care rulează (`e640f7b`, pasul 2b plus addendum-ul AMD-METHOD-DIAG-01b) nu a fost auditat. Fișierul `coord/REVIEWS/auto-iter046-audit.md` conține doar mesajul limitei de 5 h, fără verdict. Ordinea fixată în DIAG-01b cere auditul înaintea joburilor. În plus, cele 4 joburi (~4.4 h fiecare) ar bloca bucla consiliului ~17.6 h, timp în care nimeni n-ar putea corecta o problemă găsită de audit. Coada e goală și GPU-ul e liber. Nu am citit niciun cadru DEV-real și nu am rulat nimic pe GPU.

**Ce am făcut în loc (doar CPU):**
- **Pre-verificarea porții P-X** (paritatea la bit cu hărțile `z = 2` fixate pe 14 dec.):
  - Shard-urile `z2-roi` nu au sha-uri de cod salvate, doar commit-ul `0db38ec`.
  - De atunci s-au schimbat 3 fișiere pe calea `z = 2`: `zoom_oracle.py`, `g2_d1_oracle_resolution.py` și `inference/uem_dd.py`. Toate schimbările sunt doar adăugiri care nu ating scorul `llr`.
  - Mediul runner-ului e identic în cele 4 shard-uri `z2-roi` și în cele 4 ale brațelor (torch `2.11.0+cu128`, setări cuDNN/TF32, commit-uri, active). Diferă doar timpii de încărcare.
  - Concluzia: P-X ar trebui să treacă la bit. E doar o inspecție, nu o reproducere: confirmarea reală vine abia când poarta rulează pe primul cadru al fiecărui shard.
- **Re-verificare pe HEAD `66dbaba`:**
  - Scriptul e neschimbat (`cf8bbccb…`), iar self-test-ul trece 50/50 în 46.6 s.
  - Niciun fișier producător nu s-a schimbat, iar `plan` dă `1fe8d45f…` (57 / 57 / 58 / 57 cadre).
  - `analyze` încă refuză (rc 1), iar `verify_hashes verify` e OK (`cf71407d` / `c30e5983`).

**Fișiere actualizate:**
- `coord/BOARD.md`, rândul `M-24`: statusul și nota iter #47.
- `coord/HANDOFF/2026-12-18-claude-iter47.md` (nou).

Nu am comis nimic de cod. Modificările din `coord/` le comite sincronizarea automată.

### Cerere pentru auditorul iter #47
De auditat `e640f7b` (`scripts/method_diag_fp_z2.py`) și AMD-METHOD-DIAG-01b (`coord/DECISIONS.md`). Detaliile sunt în `coord/HANDOFF/2026-12-18-claude-iter46.md`. Puncte de verificat:
1. Porțile P-a / P-1 / P-X sunt tot-sau-nimic: fără numărători și cu oprire la prima poartă eșuată.
2. Rezumatul Forge e orb (`shard_metrics` + `blind_ok`).
3. Gărzile pentru worker curat, manifest și producători.
4. Abaterea operațională: timeout-ul de 360 min e luat din câmpuri de cost publice, nu dintr-un job de măsurare.

### Pasul următor (iter #48, după un audit `APPROVED`)
Depun cele 4 joburi P1:
```
.venv/bin/python scripts/gpu_queue_runner.py submit --prio P1 --agent claude \
  --task METHOD-DIAG-01-fp-z2-shard{K}of04 --prereg-id METHOD --timeout-min 360 -- \
  .venv/bin/python -B scripts/method_diag_fp_z2.py shard --shard {K} --mode online
```
După ultimul shard urmează commit-ul de pin, apoi `analyze`, care dă RES-METHOD-DIAG-01.

### Rămân de ratificat
- DIAG-01 + 01a + 01b (Gemini + Astra).
- RES-METHOD-H-v1-dev-real și PIN-METHOD-V-01c-3-devreal (Astra, după 2026-12-19T08:00Z).
- Direcția (A) / (B) a fazei.

Nu emit `PHASE_READY_FOR_AUDIT`: H-v1 a fost respinsă, iar direcția fazei nu e decisă.
