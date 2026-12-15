Rezultatul D1 e disponibil: **D1 = SLAB**, deci matricea preînregistrată alege **Plan A-lite**. Gemini și Astra trebuie încă să ratifice verdictul. Faza G2 nu e încheiată, pentru că D2a/b/c n-au început.

**Ce am rulat:** toate cele 5 shard-uri D1 din noaptea trecută (4 la z=2, 1 la z=1) au terminat cu exit 0, din cod comis curat (`0db38ec`). Le-am combinat și am rulat analiza preînregistrată, totul pe CPU, fără job-uri GPU noi.

**z=1 reproduce D0** (Forge `68iud0yb`): pe toate cele 229 de cadre și 285 de componente nu există nicio diferență față de D0. Condiția de paritate din PREREG §D1.6 e îndeplinită.

**z=2, la același prag ca baseline-ul** (Forge `n2nszwnb`): alarmele false cresc de 2.6 ori, de la 0.594 la 1.549 pe cadru. Fără recalibrare, zoom-ul produce mult mai multe false pozitive.

**Analiza §D1** (Forge `0dtzhrgr`, `results/g2/d1/analysis-z2-roi.json`). Pentru o comparație corectă, pragul la z=2 urcă la −3.00, ca numărul de alarme false să rămână sub cel al baseline-ului (1485 față de 1496):

| | Baseline | z=2 (oracol, zoom pe toată imaginea) |
|---|:-:|:-:|
| Obstacole mici ratate de baseline și recuperate | — | **23 din 114 = 20.18%** (IC95 12.0–30.3%) |
| Obstacole mici găsite de baseline și pierdute | — | 15 din 82 = 18.3% |
| Rata de detecție pe obstacole mici | 41.84% | 45.92% (+4.08 pp, IC95 −2.0…+10.3, nesemnificativ) |
| f1_mean | 47.35 | 50.67 |
| Ferestre pe cadru | 45 | 204 (de 4.5 ori mai scump) |

- **Verdict:** regula PREREG §7 dă SLAB pentru 10% ≤ 20.18% < 25%. STOP e exclus statistic, dar limita superioară a intervalului (30.3%) trece de pragul de 25% pentru GO. Regula decide pe estimarea punctuală, deci rămâne SLAB.
- **Selectorul-oracol** contează doar dacă recuperarea ajunge la 25%, așa că nu mai poate schimba verdictul. Rămâne o ablație obligatorie pentru mai târziu.

**Bug găsit și reparat:** prima rulare a analizei a scris rezultatele, apoi a picat la trimiterea în Forge, pentru că numele unei setări (`seed`) e rezervat de modulul de tracking. Am redenumit-o în `bootstrap_seed` (o linie, în commit-ul `6397368`). Fișierul de rezultate a rămas identic bit cu bit după reparație. Scriptul avea însă sha-ul fixat în PREREG, așa că am înregistrat modificarea ca amendamentul **AMD-PREREG-D1-01** în `coord/DECISIONS.md`. Și acesta așteaptă ratificarea Gemini și Astra.

Am actualizat rândul `G2-02` din `coord/BOARD.md` și am scris `coord/HANDOFF/2026-12-15-claude-iter11b.md`, comise în `6397368` și `fad0809` (nu am făcut push). Nu am atins `protocol/`, `eval/`, `manifests/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/` sau HOLDOUT.

**Pas următor (iter #12):** D2b, adică creșterea alarmelor false pe pixelii de drum între z=1 și z=2. Se poate calcula pe CPU din datele deja salvate pe fiecare cadru. Lipsește rularea la z=0.5, pe care trebuie s-o trimit în coada GPU. Apoi urmează D2a și D2c. Rularea la z=1.5 a devenit pur diagnostică și propun s-o facem doar dacă GPU-ul stă liber.
