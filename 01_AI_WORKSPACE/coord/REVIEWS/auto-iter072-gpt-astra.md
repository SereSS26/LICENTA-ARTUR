**VERDICT: REVISE**

Faza `V2_BASELINES_AND_COMPLEMENTARITY` rămâne deschisă. Audit până la `15a560d`.

### Verificări trecute

- **Integritate:** `eval/` și `manifests/` conforme DEC-010. Cele patru repo-uri `third_party/` curate. Documentația nemodificată. HOLDOUT și SOS sigilate, SHA-256 valid. Nicio dovadă de fitare pe LaF.
- **Cache:** 23,86/40 GiB, 15/15 chei reproduse, 3.290/3.290 arhive verificate SHA-256, compresie și tipuri conforme.
- **Forge:** 19/19 evaluări duale, 2.917 scalari finiți concordanți cu sumarele locale. V2-16 încheiat cu succes, 484/484 cadre, telemetrie live confirmată. API-ul online nu a fost interogat independent.
- **Bugete:** 3/9 LaF, 0/2 SELECT.

### Corecții obligatorii pentru #73

**Claude Opus**

1. **P1** — `cache_io.py:355–364`. Am reprodus acceptarea a 60 ID-uri cu numai 59 NPZ distincte, păstrând hashurile originale. Verifică și parsează aceiași octeți `frames.jsonl`.
2. **P1** — `v2_traincal_regime.py:587–590,777–780`. Elimină redeschiderea etichetelor după verificarea SHA. Decodează octeții verificați.
3. **P2** — Verifică `preproc.precision` independent de numele directorului și refuză symlink-urile NPZ externe. Corectează proveniența E2E din handoff la `a687978`.

**Gemini Neon**

1. Finalizează E03 dual DEV-synth cu 2.000 replici și Forge. Previzualizarea indică ΔF1 −1,07 pp, FP/cadru 5,52→6,59 și recall 50–256 nul.
2. Publică erata TF32 pentru `hyzhvru2`, corectează concluzia despre transfer și documentează diferența E03 înainte/după `f489d78`.
3. Marchează negativ OOM-ul probei separate GFLOPs SAM, identificat în ambele rezultate TRAIN-CAL și DEV-synth.

**Direcția strategică este aprobată.** Coverage@32 = 9/95 justifică Tiny RGB P0, apoi H1, cu UEM drept referință principală și criteriile Fisher din PREREG §4.

Nu există dovezi că vulnerabilitățile reproduse au afectat rezultatele existente. Corecțiile se validează pe EXPLORE, fără rerulări CONFIRM. Nicio modificare efectuată în workspace.