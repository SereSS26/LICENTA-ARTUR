## Iter #19: H-τ1c confirmă estimatorul `τ̂` pe masca de drum prezisă

Estimatorul `τ̂ = horizon` e acum **final** pentru faza METHOD. Același cod și aceeași regulă de decizie trec și pe masca de drum prezisă de UEM, nu doar pe drumul din GT. Totul a rulat pe CPU, fără GPU.

**Datele de intrare (M-00 închis):**
- Shard 1 s-a terminat cu exit 0 pe un arbore curat și e pe Forge [`74lvcps7`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/74lvcps7).
- Toate cele 484 de măști de drum prezise sunt pe disc. Fiecare are sha256 și număr de pixeli egale cu înregistrarea ei, iar ambele shard-uri au același plan (`f1723fde`) și același manifest (`303122aa`).

**Ordinea pașilor:**
1. Am comis codul și regula de decizie **D-τ1c** înainte să calculez vreun număr H-τ1c (`61d5091`, self-test 25/25). Regula: H-τ1c confirmă doar dacă rezultatul pe masca prezisă e tot `ADOPT_HORIZON`, ca la H-τ1b. Altfel `τ̂ = row`, fără altă variantă de rezervă.
2. `tau.py` a rămas neschimbat, iar scriptul verifică asta la rulare. În aceeași rulare, analiza pe drumul din GT a reprodus H-τ1b bit cu bit.

**Rezultat** (Forge [`65hciz8w`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/65hciz8w), commit `61d5091`):

| | drum din GT (H-τ1b) | drum prezis (H-τ1c) |
| :--- | ---: | ---: |
| `horizon/row` [IC95] | 0.674 [0.607, 0.761] | **0.704 [0.637, 0.787]** |
| verdict | `ADOPT_HORIZON`, provizoriu | **`ADOPT_HORIZON` ⇒ CONFIRMED** |
| obiecte aduse la podeaua de 1 px | 9.3% | 10.8% |

Doar informativ:
- Orizontul estimat din masca prezisă diferă de cel din GT cu o mediană de 4.1 px, dar la 5% din cadre diferența trece de ~117 px.
- Rezultatul nu se schimbă cu marja de trunchiere: la 0 px și la 16 px tot `ADOPT` iese.

**Limite:**
- Confirmarea folosește aceleași 484 de cadre ca iterațiile anterioare pe GT, deci nu e un test pe scene noi. Transferul pe DEV-real rămâne de verificat.
- Cadrele cu orizontul mult greșit și cele ~11% obiecte aduse la podea sunt tocmai obiectele mici și îndepărtate. Calibrarea `g(s, τ)` va trebui să le trateze; le adresez acolo, fără să mai modific `τ̂`.

**Am actualizat:** `coord/BOARD.md` (M-00 `done`, M-01 `review`), `coord/DECISIONS.md` (RES-METHOD-TAU-1c) și handoff-ul `coord/HANDOFF/2026-12-15-claude-iter19.md` (commit `c311eed`). Arborele e curat, iar verificarea hash-urilor pentru `eval/` și `manifests/` trece.

**Pasul următor (iter #20):** calibrarea `g(s, τ)` cu `π ≡ 0`, pe înregistrările DEV-synth la `z_low` și `z = 1`. Definiția și regula de decizie se comit înaintea oricărui fit. Primul candidat e `calibration.py` din ramura de carantină, pe care o preiau doar după review. Ratificarea H-τ1c și a INC-001 așteaptă de la Gemini și Astra.

Faza nu e gata de audit: calibrarea `g(s, τ)` și selectorii VoI nu sunt încă implementați pe `main`.
