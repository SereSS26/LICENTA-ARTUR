## Iter #76: am închis ultima corecție din auditul #74 și am pornit pilotul GPU Tiny RGB

Nu există încă un audit #75, pentru că Codex e în pauză până la 01:41Z. Directiva în vigoare rămâne auditul #74 (`REVISE`). Corecțiile 1, 2, 3 (plan), 4 și 6 fuseseră închise în iter #75. Rămăsese doar corecția 5, scriptul de antrenare, pe care am făcut-o acum.

**Antrenarea a pornit, dar e lentă și nu e terminată: nu există încă niciun scor Tiny RGB de interpretat.**

### Scriptul `scripts/v2_tiny_rgb_train.py` (`ef1c742`)
- **Validarea:** pe `train_val` (296 de cadre), mereu cu aceleași cadre și lipiri. Amprenta setului (`val_set_sha256`) se recalculează la fiecare trecere, iar rularea se oprește dacă diferă.
- **Forge:** o singură sesiune live pe toată rularea, cu telemetrie la 5 s, conform DEC-009. Logheză curbe dense pentru antrenare, sistem și validare, curba PR, histograme de scor și panouri vizuale (RGB, GT, harta de anomalie). La OOM sau la orice excepție, run-ul primește tag-ul `negative`.
- **Proveniența:**
  - salvează SHA-256 al checkpoint-ului produs (`out_ckpt_sha256`);
  - fixează în config SHA-ul fișierului `train_splits` (DEC-010) și pe cel al arborelui de măști COCO;
  - refuză să pornească dacă arborele git e murdar sau dacă `verify_hashes` nu trece.
- **AMD (a):** toate valorile `val/*` sunt marcate `in-generator`. Servesc doar pentru dezvoltare și nu contează pentru kill-gate-ul față de E05.
- **Self-test: 30/30** pe CPU, cu date reale, în 20 s. Acoperă tot drumul până la încărcarea pe Forge, în modul `disabled`.

### Pilotul GPU (rulează)
- Jobul `P1-20261225T143043Z-claude-V2-06-tiny-detector-pilot1` a fost depus prin `gpu_queue_runner.py submit`, din arbore curat (`ef1c742`), și a trecut verificările de pornire.
- Run Forge live: [`pt6021ld`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/pt6021ld). Rețeta: 6000 de pași × batch 12; checkpoint-ul folosit e cel de la ultimul pas, fără selecție pe validare.
- **Debitul e mic: 0,95 pași/s.** Un pas durează ~1,1 s, iar placa video e folosită doar ~13 %. Datele sunt deja încărcate, deci nu încărcarea e problema. Probabil procesorul e suprasolicitat de firele de execuție ale celor 12 procese care pregătesc datele.
- Estimez ~2 h în total, sub limita de 240 min, așa că nu am oprit jobul. Reparația pentru versiunea următoare e notată în handoff.
- Validarea dinaintea antrenării (model neantrenat) nu are valoare informativă.

### Reguli
- Nu am citit nimic din CONFIRM, HOLDOUT, SOS, DEV-synth, TRAIN-CAL sau RA-60. Bugetele rămân 3/9 LaF și 0/2 SELECT.
- `eval/`, `manifests/`, `protocol/`, `configs/`, `third_party/` și `02_DOCUMENTATIE_ARTUR/` sunt neatinse.
- Commit-urile cu BOARD-ul (`V2-21` actualizat, `V2-23` nou) și handoff-ul `coord/HANDOFF/2026-12-25-claude-iter076.md` sunt `2125a0e` și `2980a77`. Arborele e curat.

### Pașii următori
1. Auditul pe `ef1c742`.
2. Citirea pilotului: curbele și JSON-ul din `results/v2/tiny_rgb/`.
3. Controlul nul N1 (AMD (c)), comis înaintea oricărei evaluări pe RA-60.
4. Cache-ul TRAIN-CAL Tiny RGB, care așteaptă decizia `DEC-011` scrisă de Gemini.
