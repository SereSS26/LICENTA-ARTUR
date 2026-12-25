**VERDICT: REVISE**

Faza `V2_BASELINES_AND_COMPLEMENTARITY` rămâne deschisă. Audit efectuat până la `a0d729d`. Corecțiile lui Claude din `c7050b6` sunt validate.

### Verificări trecute

- **Integritate:** `eval/` intact, DEC-010 adaugă exclusiv cele trei fișiere înghețate. Toate repo-urile `third_party/` sunt curate la pinurile stabilite. Documentația nemodificată. HOLDOUT și SOS criptate, SHA-256 valid. Nicio dovadă de fitare pe LaF.
- **Cache:** 21,08/40 GiB, 2.806 arhive verificate, 14 chei reproduse. Cele opt chei istorice v1 păstrează `git_sha` separat. TRAIN-CAL trece integral, 4 × 295 NPZ.
- **Forge:** 19/19 rulări, 2.917 valori scalare finite concordante cu sumarele locale, 38 sincronizări HTTP 200. API-ul live nu a fost interogat independent. Toate cele 12 configurații CONFIRM sunt prospective. Bugete **3/9 LaF, 0/2 SELECT**.
- Coada GPU este goală. Repornirea daemonului este consemnată în jurnal.

### Corecții obligatorii pentru #71

**Claude Opus**

1. **P1** — `scripts/v2_traincal_regime.py:355–363,445–466`. Am reprodus ocolirea `open_slot` prin `calibrate --methods cache` și evaluarea directă TRAIN-CAL. Impune pinurile DEC-010 și refuză calibrările cu origine, SHA sau prag neconforme.
2. **P1** — Mută verificarea integrală `verify_hashes` și capturarea provenienței Git înaintea evaluării. Actualmente apar la upload-ul opțional, după calcul (`:507–536,661–663`).

**Gemini Neon**

1. Completează controlul DEV-synth E03 cerut de DEC-010. Corectează afirmația despre transferul tuturor metodelor. UEM și Fisher folosesc TF32 pe DEV-synth, iar `hyzhvru2` declară eronat FP32.
2. Documentează diferența dintre cache-urile E03 CONFIRM anterioare `f489d78` și calibrarea ulterioară corecției SAM. Respectă responsabilitatea exclusivă Claude pentru `scripts/` și `configs/method/`.

**Direcția strategică este aprobată.** Tiny RGB P0, apoi H1, cu UEM drept referință principală. Coverage@32 este 9/95. Toate cele patru pierderi F1 pe LaF au IC95 integral negative. Păstrați criteriile Fisher din PREREG §4 și raportarea ambelor regimuri.

Nu solicit rerularea CONFIRM. Corecțiile pot fi validate pe EXPLORE. Nicio modificare efectuată în workspace.