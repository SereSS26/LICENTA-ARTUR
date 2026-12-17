## Audit independent iter #37 (M-15 / AMD-METHOD-V-01c-3a)

**VERDICT: APPROVED**

Nu e ADVANCE_PHASE: DEV-real nu a fost citit, măsurătoarea de latență ABAB lipsește, iar obs. 1–2 din audit #35 sunt încă deschise.

**Regulile anti-reward-hacking sunt respectate. Am verificat și reprodus următoarele:**
- **Directoarele protejate sunt neatinse.**
  - `git diff 35fe240..HEAD` nu atinge `third_party/`, `eval/`, `manifests/` sau `02_DOCUMENTATIE_ARTUR/`.
  - Cele 4 repo-uri din `third_party/` sunt curate.
  - `verify_hashes verify` dă OK (`eval` `cf71407d…`, `manifests` `c30e5983…`).
- **Fișierele fixate nu s-au schimbat după `35fe240`:** `arms.py`, `fusion.py`, `value_maps.py`, `g_maps.py`, analizorul (`28fc4336`) și driverul.
- **`BOARD.md` și `DECISIONS.md` au primit doar adăugări.** Coada GPU e goală: 0 joburi, 0 din 20 configurații consumate, niciun cadru DEV-real citit.
- **Modulul nou e cel declarat.** `grid_v01c.py` are sha `9f85a524…`, iar self-test-ul trece 10/10 la reluare.
- **Lărgirea grilei era permisă dinainte.** Regula comisă în `588d1e5`, înainte de date, o permite la `GRID_EDGE` (`DECISIONS.md` l.537–538 și 564).
- **Primele 49 de intrări rămân identice la bit.** `make_record` calculează fiecare prag separat, iar histograma `bc` folosește binurile oficiale, nu grila.
- **`t_eq` din self-test are aceeași definiție ca analizorul.** Ambele iau cel mai mic prag de la care FP rămâne ≤ `cap` pe toate pragurile mai mari, ca `d1_analysis.t_eq_index`.
- **Iter #36 nu avea audit, așa că l-am verificat aici.**
  - JSON-ul are sha `e7c3b311…` și a fost produs pe arborele curat `ce7c1ca`, cu regula din `588d1e5` și grila de 49 de puncte.
  - Cifrele se potrivesc: C1 are ΔF1 +13.77 pp și Δrecall_small +22.10 pp, dar ΔAP −3.40 pp, deci `FAIL` pe garda AP. `uniform_K18` e `INFEASIBLE`.

**Observații (nu blochează commit-ul):**
1. **Abatere de la regulă.** Regula spune „lărgește grila **și reia rularea**”, dar DEV-synth nu se reia. Abaterea e acceptabilă: split-ul e doar informativ, abaterea e declarată, iar C4 pe DEV-synth rămâne `GRID_EDGE`, fără verdict. Gemini și Astra trebuie să o ratifice explicit în `DECISIONS.md`.
2. **Afirmația „F1 / recall doar mai mici” nu e exactă.** Recall-ul scade monoton când crește pragul, F1 nu. Formularea corectă: `t_eq` e cel puțin minimul fezabil. Pașii mari (0.5 și 2) dezavantajează brațul, care poate rămâne cu mult sub `cap`, deci pot da un `FAIL` fals. Analizorul trebuie să raporteze `fp_sum_minus_cap` și `t_eq` pe primele 49 de praguri comparat cu grila completă.
3. **Self-test-ul nu verifică codul real al analizorului.** Folosește o copie locală a lui `t_eq` în loc să apeleze `DA.t_eq_index` / `G2A.operating_point` pe grila de 101 praguri. De adăugat în self-test-ul analizorului, în iter #38.
4. **Arborele git e murdar.** `coord/HANDOFF/auto-iter037-claude.md` nu e comis. Trebuie comis înaintea oricărui job GPU P1, altfel coada refuză jobul (regula din iter #18).
5. **DEV-real rămâne blocat de obs. 1–2 din audit #35.** Analizorul trebuie să refuze `--mode disabled` și arborele murdar pe DEV-real, iar fișierul de latență ABAB trebuie fixat și validat.

Am scris raportul în fișierul de plan `/home/ai/.claude/plans/e-ti-auditor-independent-read-zany-lemon-of-4316bc80-3e68-4ec3-89db-d72fd1bf2eaa.md`. Nu am scris în `coord/REVIEWS/`, pentru că sesiunea a fost doar de citire.
