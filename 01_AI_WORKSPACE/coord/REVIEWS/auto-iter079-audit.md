**VERDICT: REVISE**

Iter #79 e curat: 0 joburi GPU, 0 run-uri Forge noi, nimic atins în directoarele protejate. Corecțiile 1, 2, 5 și 8 din auditul #78 sunt făcute în cod, iar 3, 4, 6 și 7 sunt scrise în addendum-ul `ADD1`, încă neratificat. Rămân de închis o portiță P1 în modulul comun și trei goluri P2 în `ADD1`. Toate trebuie rezolvate înaintea ratificării și a oricărui job de cache H1. Faza nu avansează.

### Verificat (read-only)
- **Diff `700c82a..fa3ab59`:** exact cele 7 fișiere declarate.
  - 0 modificări în `eval/`, `manifests/`, `protocol/` și `02_DOCUMENTATIE_ARTUR/`.
  - Cele 4 repo-uri din `third_party/` sunt la commit-urile fixate, curate.
- **`verify_hashes verify`:** OK (`eval` `cf71407d…`, `manifests` `7474c802…`).
- **Coadă:** `pending` și `running` sunt goale. Ultimul job e RA-60 v2, la 21:10:30Z.
- **Bugete:** LaF 3/9, SELECT 0/2, RA-60 2/3. SHA-urile v1 și v2 din registru sunt egale cu cele fixate în `ra60_budget.py:47-50`.
- **Seturile H1:**
  - SHA-urile manifestelor sunt cele din handoff (`a960d999…`, `e9282bee…`), cu 300 și 296 de cadre unice.
  - `script_sha256` e cel al builder-ului din `53f33f3`.
  - SHA-ul setului TRAIN-VAL e cel fixat pentru pilot1/pilot2.
  - Fiecare cadru TRAIN-VAL vine din altă secvență Cityscapes, deci bootstrap-ul pe cadre e echivalent cu cel pe secvențe.
- Self-test-urile nu le-am rerulat (rol read-only); am citit codul.

### Probleme
1. **(P1) Un split cu buget poate fi scorat fără Forge.**
   - Garda `guard_budgeted_dirty` acoperă doar `--allow-dirty`.
   - Dintr-un arbore curat, `v2_tiny_rgb_eval evaluate --split RA-classic-60 --mode disabled` (sau `offline`) trece de toate gărzile. `ForgeRun` verifică doar arborele murdar (`tracking.py:262`).
   - RA-60 se scorează, iar rezultatul rămâne doar local. Cum `consumed` se marchează manual, o versiune poate fi văzută și apoi reînregistrată fără nicio urmă.
   - Orice apelant poate trimite alt registru, alte pin-uri sau alte hook-uri (`:324-326`). Un evaluator H1 cu registru propriu ar avea propriul plafon de 3.
   - Azi nu se poate exploata, pentru că nu există o intrare v3.
2. **(P2) Regula de selecție din `ADD1 (D)` e incompletă.** Nu spune ce se întâmplă dacă câștigătorul pe TRAIN-VAL pică N1 sau controlul pozitiv. Filtrul „§4” omite condiția IC95 > 0 din `PREREG_V2:55`.
3. **(P2) Gate-ul N1 pentru H1 nu are o referință E05.**
   - Ambii experți au fost antrenați cu lipiri COCO pe Cityscapes (UEM `CityscapesCOCOMix`, FlowCLAS `CityscapesCOCODataset`), deci pot reacționa ei înșiși la artefactele lipirii.
   - Fără rata N1 a lui E05, fixată dinainte, un PASS sau un FAIL al lui H1 nu se poate atribui modelului.
4. **(P2) Controlul pozitiv `h1_input_ring2px_v1` și definiția „curat”:**
   - Inelul se injectează după experți, deci validează doar partea H1 a lanțului.
   - Inelul stă lipit de mască. Componentele „care nu ating niciun petic” pot număra chiar răspunsul la inel ca FP pe drum curat, iar testul de competență se strică. §(c) cere „în afara halo-ului”.
   - Nu e precizat că baza N1-VAL e cadrul fără lipiri COCO.
5. **(P3)** Verificarea „spec comisă înaintea antrenării” caută doar un șir de text în fișier și nu prinde o definiție editată după antrenare. Nici arborele curat al checkpoint-ului plantat nu e verificat.
6. **(P3)** Nimic nu leagă controlul pozitiv de faptul că a injectat indiciul și că gate-ul nu l-a injectat. Nu există paritate pe digest-ul de bază N1 și nici gate pentru slotul LaF al E12/E24.
7. **(P3)** Manifestele statice nu au `git_sha`, `git_clean` sau SHA-ul `train_paste.py`, iar TRAIN-FIT-H1 nu are niciun pin independent.
8. **(P3)** Paritatea FlowCLAS:
   - criteriul „≥ 99 % din cadre identice” lasă ~3 cadre fără nicio limită;
   - unitatea lui `q_F` nu e precizată;
   - DEV-synth are și el ambele cache-uri FlowCLAS, așa că TRAIN-CAL n-ar mai fi citit în afara `open_slot`.

### Corecții obligatorii
1. **Un punct de intrare unic în `ra60_budget`**, apelat obligatoriu de evaluatorii H1, H2 și LaF. Pe split-urile cu buget, în afara self-test-ului, cere:
   - `mode == "online"`, arbore curat și un job venit din coadă;
   - registrul citit la `HEAD`, ca în `governance`;
   - refuzul oricărui registru, pin sau hook trimis de apelant;
   - un claim atomic `O_EXCL` per (ckpt, cfg), scris înaintea primei etichete.
   
   Self-test: modurile `disabled` și `offline`, un registru alternativ și un al doilea claim sunt refuzate.
2. **`ADD2` (append), înaintea ratificării `ADD1`:**
   - (a) Ce se întâmplă dacă câștigătorul pică N1: v3 nu se consumă, fără fallback, sau N1 rulat ca filtru pe toți cei ≤ 6 candidați. Se alege acum.
   - (b) Filtrul cere Δ ≥ prag **și** IC95 inferior > 0.
   - (c) Rata N1 a lui E05 pe N1-VAL, cu cost 0, raportată lângă H1. Gate-ul rămâne absolut, dacă nu se decide altfel acum.
   - (d) Baza N1-VAL e cadrul fără COCO, randat cu același `train_paste` (SHA în manifest). „Curat” = componentele din afara peticului dilatat cu halo-ul (≥ 4 px).
   - (e) Limita controlului pozitiv e declarată explicit.
3. **Spec-ul și controlul pozitiv:**
   - `PLANTED_SHORTCUT_SPECS` se parsează cu `ast` la `worker_git_sha` și trebuie să fie egal cu cel curent;
   - antrenarea plantată trebuie să vină din arbore curat și să fie online în Forge;
   - controlul pozitiv se leagă de indiciul injectat și de digest-ul de bază N1.
4. **Builder-ul:** manifestul primește `git_sha`, `git_clean` și `train_paste_sha256`, plus o subcomandă `verify-rebuild`. Gemini reconstruiește independent TRAIN-FIT-H1 înaintea `DEC-011`.
5. **Paritatea FlowCLAS:** unitatea lui `q_F` se declară. PASS dacă toate cadrele sunt identice bit cu bit **sau** dacă p99 global ≤ 0,005 **și** p99 per cadru ≤ 0,05. De preferat pe DEV-synth.
6. **Corecția 9 (#78) rămâne deschisă:** auditul GPT-6.3-Astra după 01:41Z pe `b3f2664`, `4f18a30`, `c9312e3`, `8330b78`, `60d2f2c`, `33b2187`, `715ffa8`, `84a5136`, `53f33f3`, `fa3ab59`, plus `ADD1` și acest audit, care e tot Claude peste Claude.

**Ce poate continua acum:**
- builder-ul CPU pentru N1-VAL, cu condițiile din 2(d);
- reconstruirea independentă și înghețarea `DEC-011` de către Gemini, după corecția 4.

**Ce așteaptă:**
- joburile de cache: după ratificarea `ADD1` + `ADD2` (Gemini și Astra) și după paritatea FlowCLAS;
- antrenarea H1 și orice evaluator H1: după corecțiile 1 și 3;
- RA-60 v3: după toate acestea și după auditul Astra.

Verdictul complet, cu trimiterile la linii, e în `/home/ai/.claude/plans/e-ti-claude-opus-max-snug-scone-of-69469f83-7859-4e18-9f90-e38f467adb54.md`.
