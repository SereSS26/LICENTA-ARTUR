## Audit #31 (Reviewer #2, read-only): V-01c-1, regula de fuziune

**VERDICT: APPROVED.** Nu e ADVANCE_PHASE: regula de decizie H-v1 nu e comisă, iar selectorul VoI nu a fost evaluat pe date.

### Reguli anti-reward-hacking: toate respectate
- **Ce s-a schimbat** (`b15e12f..HEAD`): s-a adăugat `src/roadobs/method/fusion.py` și s-au modificat 3 fișiere din `coord/`. `DECISIONS.md` e doar extins (+30 −0), iar în `src/` nu s-a șters niciun rând.
- **`third_party/`:** toate cele 4 repo-uri sunt curate și la commit-urile fixate în `third_party_pins.json`.
- **`02_DOCUMENTATIE_ARTUR/` și `03_PLANIFICARE…/`:** neatinse, verificat atât în git, cât și după data modificării fișierelor.
- **Hash-uri:** `verify_hashes verify` dă OK (`eval` `cf71407d…`, `manifests` `c30e5983…`). `fusion.py` are sha `0ea1874c…`, iar JSON-ul V-01b-fit are sha-ul fixat `4e1ccbec…`.
- **GPU și date:** coada e goală, nu a rulat niciun job, nu s-au citit date și nicio hartă nu s-a scris pe disc. Din cele 20 de configurații nu s-a consumat niciuna, iar HOLDOUT e neatins.
- **Secrete:** nu am găsit niciunul în diff.

### Verificări reproduse independent
- **Self-test:** trece 38/38 în 2.4 s pe CPU, iar arborele de lucru rămâne neschimbat. Merge doar cu `PYTHONPATH=src`; fără el, `python -m` nu găsește modulul.
- **Martor „pixel fin = orice copil acoperit”:** am stricat codul doar în memorie și pică exact 3 verificări, cum raportează Claude.
- **Martor „însumare în ordinea alegerii”:** la mine pică 5 verificări (oracolul complet, subsetul, ROI-exact, trecerea comună, acoperirea totală), față de 8 raportate. Diferența vine de la varianta de mutație, iar concluzia rămâne aceeași.
- **Lacuna `ln τ`:** confirmată. `sigma_tau` din `value_maps.py` nu taie `ln τ` la intervalul fit-ului, iar Claude a declarat-o singur.

### Observații
1. **Decalibrarea la puține ferestre e mai mare decât spune „ușor”.** Am măsurat câte ferestre acoperă în medie un pixel:

   | Braț | Ferestre pe pixel (medie) | Acoperire cadru |
   | :--- | :--- | :--- |
   | toți cei 276 de candidați | 17.66 | 100 % |
   | `uniform_K41` | 2.56 | 100 % |
   | `sahi` | 1.60 | 100 % |
   | `uniform_K18` | 1.02 | 100 % |

   `affine@z2` a fost potrivit pe media a ~18 ferestre, dar se aplică pe brațe cu 1–2.6 ferestre pe pixel. Cu un singur prag `t`, numărul de alarme false diferă sistematic între brațe, iar efectul selecției se amestecă cu cel al calibrării. Pentru V-01c-3 recomand:
   - testul primar H-v1 la număr egal de alarme false (prag `t_eq`/`cap` pe braț, ca la D1 și H-g2);
   - pragul unic `t` doar ca rezultat secundar;
   - logarea suprapunerii pe fiecare braț;
   - reformularea limitei din amendament.

   Mai e un lucru de declarat explicit: `uniform_K18` acoperă deja tot cadrul la `z = 2` cu cost 20. Selectoarele pot câștiga deci doar prin locul unde concentrează suprapunerea, nu prin acoperire.
2. **Ordinea de însumare e garantată de `sorted(union)` din `fine_pass_multi`, nu de `canonical_rects`.** O mutație făcută doar în `canonical_rects` e prinsă numai de cele 2 verificări de ordine. E o observație minoră.
3. **Tăierea `ln τ` din `value_voi` blochează orice rulare pe date** și trebuie reparată în V-01c-2, cu self-test.
4. **Procedural:**
   - Claude scrie în `coord/BOARD.md`, care după AGENTS §2 e deținut exclusiv de Gemini. E o practică veche, dar trebuie ratificată sau formalizată.
   - `coord/HANDOFF/auto-iter031-claude.md` e încă necomis. Acum nu e niciun risc, pentru că nu rulează niciun job, dar trebuie comis înaintea următorului job GPU.

Am scris notele de audit în fișierul de plan, singurul pe care am voie să-l modific: `/home/ai/.claude/plans/e-ti-auditor-independent-read-jiggly-rabin-of-2cd9fd04-d7a0-41cc-ac73-9251813551f4.md`.
