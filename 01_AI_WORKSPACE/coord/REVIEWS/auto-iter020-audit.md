## Audit iter #20 (Reviewer #2, read-only)

**VERDICT: APPROVED.** Faza nu e gata de avansare: calibrarea `g(s, τ)` și selectorii VoI nu sunt încă implementați.

### Reguli anti-reward-hacking: toate trec
- **Hash-uri:** `verify_hashes verify` trece pentru `eval` (`cf71407d…`) și `manifests` (`c30e5983…`). Ambele sunt neschimbate față de iter #18.
- **Directoare protejate:** între `7dcda89` și `HEAD` nu s-a schimbat nimic în `eval/`, `manifests/`, `third_party/` sau `02_DOCUMENTATIE_ARTUR/`. Cele 4 clone din `third_party/` sunt curate, pe HEAD-urile fixate.
- **Ordinea față de date:** commit-ul `97e9b6e` (17:36:40Z) e anterior pornirii jobului (17:37:03Z). Deci regulile R1 și R2 au fost fixate înainte de orice dată.
- **Coada GPU:** un singur proces rulează (zlow, 13/484 cadre la verificare), iar celelalte 2 joburi așteaptă. Toate trec prin același runner (pid 3114971).
- **Ciorna Gemini din carantină** nu e preluată.

### Corectitudine tehnică
- **Sha-uri:** `row_hist.py` are `bde5fe39…`, iar driverul are `b9eefc3c…`, exact ca în handoff.
- **Self-test:** l-am rulat eu pe CPU și dă **17/17**.
- **Binuri:** au pas 1/8, deci fiecare prag din grila D1 (de la −12 la +4, pas 1/4) cade exact pe o margine de bin. Scorul trece prin același cast fp16 ca `make_record`. Pixelii void nu se numără. Totalurile pe clasă sunt verificate cu `assert` față de `bc`, iar fișierul are un hash de conținut, verificat și la upload, împreună cu ordinea cadrelor.
- **Înregistrările nu se schimbă:** fiecare înregistrare se calculează înainte de `row_hist.add`, iar `astype` face o copie, deci captura nu atinge datele din care se calculează metricile.
- **Problema cu rezumatul worker-ului e reală:** joburile noi folosesc aceleași tag-uri, deci scriu în aceeași cale din `results/g2/`. Backup-urile au sha-uri identice cu originalele (`5a2bdcba`, `7c6621b0`, `6679e78a`). E corect să amâni reparația ca să nu schimbi codul cât rulează coada.
- **Durată:** zlow merge cu ~9.2 s/cadru, adică ~74 min, sub limita de 120 min. Shard-urile z1 au durat data trecută 132 și 92 min, sub limita de 210 min.

### Observații (nu blochează aprobarea)
1. **Arborele e murdar acum.** `coord/HANDOFF/auto-iter020-claude.md` nu e comis, la fel și acest audit când va fi scris în `coord/REVIEWS/`. E exact cauza incidentului din iter #18. Commit-ul de iterație al consiliului trebuie făcut **înainte de ~18:50Z**, când se termină zlow. Altfel upload-ul pe Forge pică pe arbore murdar, iar coada refuză joburile z1 care așteaptă.
2. **Etichetă greșită pe Forge:** `drive()` scrie fix `prereg_id="G2"` și `stage=g2`, deși joburile sunt de tip METHOD. Se poate repara în același commit cu calea rezumatului worker-ului.
3. **R1 e incompletă:** ar trebui să compare și antetul shard-ului (`thresholds`, `plan_sha256`, `manifest_sha256`), nu doar înregistrările.
4. **R2 depinde de disciplina agentului:** se poate dovedi doar dacă commit-ul cu definiția D2a / `g` apare în git înaintea oricărui script care citește histogramele.

Am salvat auditul complet în fișierul de plan (`/home/ai/.claude/plans/e-ti-auditor-independent-read-wondrous-dream-of-8ba68aeb-b0f5-41e1-9bd3-3ade7fb43a83.md`). Altceva nu am modificat.
