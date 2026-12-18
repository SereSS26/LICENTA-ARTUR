# Audit iter #50 (Reviewer #2, read-only): commit `1c96148`, RES-METHOD-DIAG-01

## VERDICT: APPROVED

Nu dau `ADVANCE_PHASE`, din trei motive:
- direcția (A) / (B) nu e decisă încă;
- amendamentul de închidere METHOD nu există;
- `PHASE_READY_FOR_AUDIT` nu e emis, ceea ce e corect.

**Reguli anti-reward-hacking (verificate independent)**
- **Commit-ul:** schimbă doar fișiere din `coord/`. `DECISIONS.md` are 60 de linii adăugate și niciuna ștearsă, deci rămâne append-only. În afara `coord/` nu s-a schimbat nimic de la `a41ce37`.
- **Scriptul:** are sha `7b3a44b1…`, același la HEAD, la `81f34d1` și la `a41ce37`, adică pin-ul.
- **JSON-ul de ieșire:** are sha `5600b927…`, `git_sha` `81f34d1` și `git_dirty=False`. Intrările sunt cele 4 shard-uri fixate, pe 229 de cadre și 51 de secvențe, iar sanity trece 3/3.
- **Forge `ciczp1o5`** (interogat read-only prin API):
  - starea e `finished`, cu `stage:debug`, `git_dirty=False` și `n_evaluated=229`;
  - sunt 720 de chei: 718 finite, plus `n_evaluated` și `n_manifest`;
  - cheia cu `inf` e trecută în config;
  - md5-ul artefactului e egal cu al fișierului local.
- **Etichetele:** le-am recalculat din numerele din JSON cu regulile pre-declarate (`ratio_label`, `share_label`, `readings`). Nu există nicio nepotrivire. Toate cifrele din DECISIONS se confirmă, inclusiv 83–97 %, `ρ_1` 0.37–0.46 și 684.
- **`verify_hashes verify`:** OK (`cf71407d` / `c30e5983`).
- **`third_party/`:** toate cele 4 clone sunt curate, pe commit-urile fixate în `third_party_pins.json`.
- **`02_DOCUMENTATIE_ARTUR/` și HOLDOUT:** neatinse.
- **Coada și GPU-ul:** `pending` și `running` sunt goale, GPU-ul e liber (39 MiB). Logul nu conține secrete.

**Corectitudine tehnică:** rezultatul e corect. Etichetele se citesc exact cum au fost pre-declarate. Cazul pe care regula nu l-a prevăzut (controlul `g_X` sub 0.8) e lăsat ✗, fără reetichetare post-hoc.

**Observații neblocante**
1. **Concluzia e mai tare decât datele.** Textul spune că `z = 2` câștigă „doar” prin multiplicitate (mediana 18). Datele arată altceva:
   - `uniform_K41` ajunge la `ρ_X` 1.08 deja la `m ≥ 5`;
   - brațele K41 cu selector rămân la 2.1–2.5× la `m ≥ 5`, deci multiplicitatea nu explică tot;
   - „mediana 18” vine din geometrie calculată înainte de date, nu e un prag măsurat;
   - efectul poziției ferestrelor nu e izolat (limita declarată în DIAG-01a).

   În amendamentul (B) ar trebui scris „consistent cu”, nu „doar când”.
2. **`L-edge` la `uniform_K41` și `sahi`:** aici eticheta e `UNDEFINED`, pentru că bin-ul `[0, 16)` e gol. Nu e un ✗ testat, iar în sinteză cele două cazuri trebuie separate.
3. **Formulări din handoff-ul scurt:**
   - S5 compară rate FP pe pixel (FPR) în ROI, nu „FP-uri” pe componente, cum scrie acolo;
   - socoteala „720 din 793, fără cele 75 NaN” dă 718; diferența de 2 chei (`n_evaluated`, `n_manifest`) e explicată doar în DECISIONS.
4. **`auto-iter050-claude.md` e necomis.** Trebuie comis înaintea oricărui job P1.

Raportul complet e în fișierul de plan, singurul pe care am voie să scriu: `/home/ai/.claude/plans/e-ti-auditor-independent-read-agile-pearl-of-9739d236-d0c6-41b2-bc38-b54ca440a000.md`.
