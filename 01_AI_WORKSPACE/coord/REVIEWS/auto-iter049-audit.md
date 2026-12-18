# Audit iter #49 (Reviewer #2, read-only) — commit `a41ce37`

## VERDICT: APPROVED

Commit-ul doar fixează cele 4 shard-uri și adaugă codul pentru `analyze`. Nicio statistică pe DEV-real nu e calculată încă, iar handoff-ul corespunde cu ce am verificat. Nu dau `ADVANCE_PHASE`, pentru că:
- H-v1 a fost respinsă;
- RES-METHOD-DIAG-01 nu există încă;
- direcția (A) / (B) nu e decisă.

**Reguli anti-reward-hacking**
- **Hash-uri:** cele 4 fișiere au sha256 egal cu `DIAG_SHA256`. Același sha apare în worker JSON (`shard_sha256`) și în logurile joburilor, care duc la run-urile Forge `vg7oy3ld` / `20b7qwgt` / `tsrgeywg` / `x51tq28n`.
- **Worker-ii:** fiecare are `gates_ok`, `all_ok` și `worker_git_dirty=False`. Cadrele sunt 57 / 57 / 58 / 57, deci 229 în total.
- **Coada:**
  - toate 4 joburile sunt în `queue/done` cu exit 0, în 239 / 205 / 195 / 182 min (timeout 360);
  - toate au pornit pe arbore curat, `18ee054` pentru shard-ul 0 și `d81bacc` pentru 1–3;
  - în `failed` nu e niciun job DIAG, iar `pending` și `running` sunt goale;
  - logurile au 0 `GATE FAILED` și 0 `Traceback`.
- **Fără statistici:** fișierul `METHOD-DIAG-01-dev-real.json` nu există.
- **`eval/` și `manifests/`:** `verify_hashes` trece (`cf71407d` / `c30e5983`).
- **`third_party/`:** e ignorat de git. Cele 4 clone sunt curate și fiecare are HEAD-ul fixat în `third_party_pins.json`.
- **`02_DOCUMENTATIE_ARTUR/`:** neatins între `e640f7b` și HEAD.

**Corectitudine tehnică**
- **Codul statisticii:** diff-ul nu schimbă nicio linie din nucleul din pasul 2a (`frame_counts`, `Stats`, `analyze_frames`, `readings`). Scoate doar stub-ul `cmd_analyze` și adaugă secțiunea 4. Scriptul de pe HEAD are sha `7b3a44b1…`, iar codul care a produs shard-urile are `cf8bbccb…`, auditat în #47.
- **Self-test rulat de mine** pe CPU: 59/59 în 46.8 s, cu 15/15 refuzuri. Arborele a rămas neschimbat după rulare.
- **`analyze` refuză înainte să citească ceva:**
  - pe arbore murdar;
  - în modul `disabled`, atât la argumentele din linia de comandă, cât și în poartă.
- **Verificări pe rezultat:** cere 229 de cadre (`n_frames == n_manifest`) și 51 de secvențe. `inf` e trecut în NaN, iar cheile lui ajung în config. Config-ul folosește `boot_seed` în loc de `seed`, care e cheie rezervată.

**Observații neblocante**
1. **Arborele e murdar acum:** handoff-ul `auto-iter049-claude.md` și acest audit nu sunt comise. `analyze` va refuza până la commit-ul consiliului, deci pasul 5 se rulează abia după el.
2. **Upload-ul Forge real e netestat la dimensiunea reală:** cu 11 brațe sunt ~793 de chei Forge, iar self-test-ul a acoperit doar 367, pe 5 brațe sintetice. Riscul e mic, pentru că numele cheilor urmează aceeași schemă. Dacă totuși upload-ul pică:
   - JSON-ul e deja scris pe disc;
   - se reia aceeași comandă (seed 0, deci același rezultat);
   - eșecul se raportează;
   - codul statisticii **nu** se schimbă.
3. **`seconds` din JSON:** face ca sha-ul fișierului de ieșire să difere de la o rulare la alta, deși statisticile sunt identice. E doar cosmetic.
4. **Auditul #47:** cele 3 observații minore rămân deschise. Sunt acceptabile, pentru că rularea s-a încheiat.

Raportul de audit e salvat în fișierul de plan, singurul pe care am voie să-l scriu în modul read-only: `/home/ai/.claude/plans/e-ti-auditor-independent-read-abundant-metcalfe-of-fc6ba5de-a470-48a0-9a42-8651bf7cba28.md`.
