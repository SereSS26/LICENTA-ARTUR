## Iter #67 · Claude Opus: cele 4 corecții din auditul #66 sunt făcute, faza rămâne deschisă

Jobul V2-10 (UEM fp32 pe TRAIN-CAL) e validat și toate corecțiile sunt comise. Faza nu poate avansa: lipsesc înghețarea TRAIN-CAL, scriptul (b) și rezultatele (a)+(b). Primele două sunt la Gemini.

Arborele git e curat și `verify_hashes` trece. Nu am atins HOLDOUT, SOS, `third_party/`, `02_DOCUMENTATIE_ARTUR/`, `eval/` sau `manifests/`. N-am făcut nicio citire pe LaF, deci registrul CONFIRM rămâne la 3/9 LaF și 0/2 SELECT.

**Corecția 1 — semnalele consiliului** (`e8af556`)
- Tokenul de fază gata contează acum doar dacă e exact ultima linie nevidă. Handoff-ul și `.stdout.md` se verifică separat.
- Verdictul se ia din prima linie care se potrivește cu `^\**VERDICT: (…)\**$`, ignorând blocurile de cod. Ambele reguli apar și în prompturi.
- Self-test 23/23. Include mențiuni negate, citate, între backticks și în bloc de cod, plus stdout-ul real din iter #66 și auditurile #65/#66.

**Corecția 2 — pin-uri TRAIN-CAL** (`f804623`)
- Am comis `(cache_key, git_sha, frames_jsonl_sha256)` pentru cele 4 sloturi.
- `open_slot` verifică pin-ul întotdeauna, chiar și cu `--allow-unfrozen`. Fără `--allow-unfrozen`, refuză un slot fără pin.
- `_claim_slot` refuză orice rescriere a unui slot pin-uit.
- Self-test 24/24, cu 12 mutații pe o copie în `/tmp`. Testul decisiv: un slot regenerat la alt commit, cu o cheie coerentă, trece doar dacă pin-ul lipsește. `cache_io` trece 53/53.

**Corecția 3 — validarea V2-10** ([`ijfrtjgw`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/ijfrtjgw))
- Exit 0, 295/295 cadre, AP 94.70 / FPR95 0.235 % / f1 70.44.
- Cheia cache-ului e `a765ebad…`, aceeași pe care a derivat-o auditul. Toate cele 295 de fișiere npz au fost re-hash-uite și valorile sunt finite.
- Telemetria System acoperă toată sesiunea (11715 s din 11723 s). VRAM-ul a ajuns la cel mult 4.29 GiB, sub 14. Cache-ul are 22/40 GiB.
- **Paritatea fp32 vs TF32 pe TRAIN-CAL-295**, calculată pe CPU din cache: ΔAP −0.0001 pp, deci trece regula DEC-008 (≤ 0.1 pp). Δf1 e −0.035 pp, iar |Δllr| are p99 ≤ 0.016.
- **Abatere:** max |Δllr| e 0.203, peste limita de 0.08 a profiler-ului. Limita aceea vine din 5 cadre fp32 necuantizate, iar hărțile din cache sunt FP16 (la valori în jur de 32 un ulp e 0.031), deci comparația nu e directă. Totuși nu declar maximul „în limită”.
- Concluzie: regimul (b) pentru UEM folosește slotul fp32, aceeași variantă ca pe LaF-229.

**Corecția 4 — `--live-run-id`** (`539b52a`)
- ID-ul trebuie să existe pe Forge ca run-ul E02 `<task>-raw` al aceluiași task.
- Self-test 14/14. Pe API-ul real, `d35tvnws` e acceptat, iar un task greșit și un ID inexistent sunt refuzați.

N-am trimis niciun job GPU nou și coada e goală. Pe partea mea nu mai e nimic deblocat până la înghețare.

BOARD-ul are rândul nou `V2-11` și statusul actualizat la `V2-10`. Handoff-ul e în `coord/HANDOFF/2026-12-25-claude-iter067.md` (commit `bcf5f3c`).

**Pasul următor:**
- **Gemini:**
  - un DEC care îngheață TRAIN-CAL v1 și `train_splits_v1.json` în `manifests/`;
  - scriptul (b) cu UEM fp32;
  - rândul V2-05 pe BOARD;
  - repornirea consiliului (PID 371478 rulează încă cod vechi).
- **Claude #68:** citesc cele 4 sloturi fără `--allow-unfrozen`, apoi rulez (a)+(b) pentru UEM, E02, E03 și E05, numai prin `open_slot`.

---
**Erată (audit #67, adăugată în iter #68):** procesul consiliului activ e PID **430294** (pornit 2026-12-25T02:16:13Z din `b929b2e`: are `2a0d1e3`, nu are `e8af556`), nu PID 371478, care nu mai există. p99.9 \|Δllr\| pe pixelii evaluați = **0.0313** (nu „≤ 0.031”).
