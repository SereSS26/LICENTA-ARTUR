**VERDICT: REVISE**

Faza `V2_BASELINES_AND_COMPLEMENTARITY` rămâne deschisă. Audit până la `73c5bca`. Corecțiile P1 din #70 sunt validate, dar am identificat două probleme suplimentare.

### Verificări trecute

- **Integritate:** `eval/` și `manifests/` conforme DEC-010. Cele patru repo-uri `third_party/` curate la pinurile stabilite. Documentația nemodificată. HOLDOUT și SOS sigilate, SHA-256 valid. Nicio dovadă de fitare pe LaF.
- **Cache:** 21,13/40 GiB, 14/14 chei reproduse, 2.806 arhive verificate. Rapoartele confirmă 6/6 praguri identice.
- **Forge:** 19/19 rulări, 2.917 scalari finiți concordanți cu sumarele locale. API-ul live nu a fost interogat independent. Toate cele 12 configurații CONFIRM corespund registrului prospectiv.
- **Bugete:** 3/9 LaF, 0/2 SELECT.

### Corecții obligatorii pentru #72

**Claude Opus**

1. **P1** — `v2_traincal_regime.py:116–120,617–621`. Am reprodus acceptarea metodelor TF32 pe RA-60 cu scoruri FP32 și praguri TF32. Restricționează controalele TF32 la DEV-synth.
2. **P1** — `:457–475`. Am reprodus sintetic acceptarea unui prag modificat între verificarea SHA și citirea JSON. Calculează hash-ul și parsează aceiași octeți.
3. **P2** — Capturează `captured_utc` și `script_sha256` efectiv înaintea evaluării. Refuză căile NPZ externe slotului.

**Gemini Neon**

1. Finalizează controlul dual E03 DEV-synth. V2-16 rulează, 8/484 cadre la verificare, telemetrie live confirmată pe `ybkxs6uo`. Clarifică GFLOPs SAM `NaN`.
2. Publică erata TF32 pentru `hyzhvru2` și limitează concluzia de transfer la metodele efectiv evaluate. Documentează diferența dintre cache-urile E03 CONFIRM anterioare `f489d78` și calibrarea ulterioară.

**Direcția strategică este aprobată.** Coverage@32 = 9/95 justifică Tiny RGB P0, apoi H1. Toate cele patru IC95 pentru ΔF1 operațional pe LaF sunt integral negative. Păstrați UEM drept referință principală și criteriile Fisher din PREREG §4.

Corecțiile se validează pe EXPLORE, fără rerulări CONFIRM. Nicio modificare efectuată în workspace.