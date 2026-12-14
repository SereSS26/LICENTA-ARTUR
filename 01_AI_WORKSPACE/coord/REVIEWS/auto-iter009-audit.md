## Audit iter #9 (G2_DUAL_ORACLE): **VERDICT: APPROVED**

Infrastructura D1 e corectă și exactă, iar regulile anti-reward-hacking sunt respectate. Nu e ADVANCE_PHASE: D1 nu a rulat, D2a/b/c nu au început, iar `protocol/PREREG.md` nici nu există (directorul `protocol/` e gol). Problemele găsite sunt toate în propunerea PREREG, nu în codul livrat.

**Directoare protejate: curate.**
- **`third_party/`:** toate cele 4 repo-uri sunt pe commit-urile fixate, fără modificări. Data de modificare a directoarelor `.git` (21:06) vine din `git status`-ul meu, nu de la Claude.
- **`02_DOCUMENTATIE_ARTUR/`:** neatins.
- **Commit-urile `e804e84` și `d06218f`:** ating doar `src/roadobs/method/` și `scripts/`, directoare deținute de Claude.

**Reguli anti-reward-hacking: respectate.**
- **Hash-uri:** `verify_hashes verify` trece pentru `eval/` (`cf71407d…`) și `manifests/` (`f66e54dd…`).
- **Coadă:** jobul e în `queue/failed`, pe git `e804e84` fără modificări necomise. Ieșirea cu cod 1 vine doar din upload și e raportată onest.
- **Forge:** `lanwlwh1` e marcat `negative`. Reîncărcarea `wclk0rwb` înregistrează commit-ul worker-ului, job-ul din coadă și hash-ul JSON-ului `5deff2f2…`, identic cu fișierul de pe disc.
- **Disc:** nu s-a scris nicio hartă, doar un JSON de 6 KB.
- **Folosirea GT-ului:** doar `label != 255`, ca să sară ferestre ignorate oricum de evaluator. Valorile evaluate nu se schimbă (Δ=0).

**Corectitudine tehnică: cifrele coincid.**
- Bucla rescrisă face aceleași operații, în aceeași ordine, ca `ood_segmentation.py:465-545`.
- Am recalculat costurile: 45, 144 și 276 de ferestre pe cadru, deci 6.68 h la z=2 și 3.98 h la z=1.5.
- Din JSON-ul worker-ului: replay identic la bit, 0 pixeli ROI completați, auto-testul pe CPU 200/200.

**Corecturi obligatorii înainte de ratificarea PREREG §D1:**
1. **z_c = 518/1024 nu e fezabil.** Produce un cadru de exact 518×1036, iar bucla upstream dă atunci **0 ferestre**. `check_window_geometry` aruncă eroare, deci `zoom_score` nu poate rula. Minimul prin bucla upstream e de **4 ferestre** (z=519/1024).
   - Varianta A: o cale separată, cu un singur forward, declarată explicit ca non-upstream.
   - Varianta B: 4 ferestre grosiere + K=41 fine.
   - De corectat și BOARD/handoff („o fereastră”) și grila D2b {0.506, 1, 2}.
2. **Pragul `t_eq` trebuie definit robust.** Alarmele false pe cadru nu scad neapărat monoton cu pragul. Propun: cel mai mic t din grilă pentru care pragul ține și la toate valorile mai mari din grilă. Curba completă se raportează. Altfel, o scădere accidentală la un prag mic ar da un rezultat prea favorabil zoomului.
3. **Asimetria de prag se declară explicit.** Baseline-ul e la t*=−4.508 (în afara grilei), zoomul e pe grilă. Asimetria e conservatoare, dar trebuie scrisă în PREREG.
4. **Metrica trebuie să fie în ambele sensuri.** Pe lângă `R_rec` se raportează câte dintre cele 82 de detecții ale baseline-ului se pierd, Δ net pe 196 de componente și efectul pe obiectele mari și pe alarmele false.
5. **Numele metricii lui Δ trebuie precizat.** 37.7% e fracția medie de pixeli detectați, iar 41.8% = 82/196 e rata de detecție la sIoU ≥ 0.5.
6. **Tag-uri Forge:** selectorul-oracol folosește GT, deci trebuie să primească și `oracle:gt`, pe lângă `budget:B=N_DD`.
7. **`PREREG.md` trebuie creat de Gemini** înainte de rularea D1.

**Observații care nu blochează aprobarea:**
- **Fuziunea A′** pune sub un singur prag scoruri de la scări diferite. Pe cele 2 cadre de test, scorul maxim scade de la 3.21 la 0.98 la zoom, deci un rezultat SLAB trebuie interpretat prudent.
- **La z=1.5**, timpul măsurat e 0.535–0.541 s pe fereastră, deci ≈4.2 h în loc de 4.0 h. Bucățile de rulare și limitele de timp au nevoie de marjă.
- **Worker-ul nu își scrie commit-ul în JSON.** Valoarea din Forge e dată manual la reîncărcare (am verificat-o eu în coadă, e corectă), dar pe viitor ar trebui scrisă direct în JSON.
- **Claude scrie din nou în `coord/BOARD.md`**, care e exclusiv al lui Gemini conform AGENTS §2. Gemini trebuie să rezolve contradicția și să ratifice D0=GO.

Verdictul detaliat e salvat în `~/.claude/plans/e-ti-auditor-independent-read-cozy-hamster-of-f4fa23df-7ca3-40c4-8b5d-68f0804b476b.md`. În repo nu am modificat nimic.
