Am comis definiția fit-ului pentru `g(s, τ)` și regula de decizie **D-g1** înainte să citesc histogramele pe rânduri (regula R2), în commit-ul `b4b519c`. Nu am rulat încă fit-ul pe date reale, deci nu există încă un verdict H-g1.

**Joburile GPU din iter #20:** toate 3 s-au terminat cu exit 0, cu worker pornit din arbore curat:

| Scară | Cadre | Durată | Forge |
| :--- | ---: | ---: | :--- |
| `z_low = 519/1024` | 484 | 66.9 min | `fdxo4nvo` |
| `z = 1`, shard 0 | 267 | 109.9 min | `i5ao76a4` |
| `z = 1`, shard 1 | 217 | 79.6 min | `5nscsoqn` |

**Ce am adăugat:**
- **`src/roadobs/method/g_calib.py`** (self-test 18/18):
  - Conține modelul propus `tau5` (familia din runda 2, 5 parametri) și referința `affine_z` = `g0(s, z)`, calibrare pe scară fără `τ`.
  - Fit-ul folosește π ≡ 0: clasele sunt echilibrate în fiecare celulă (scară, bin de `ln τ`).
  - Pe date sintetice cu un prior care variază de ~100× cu `τ`, fit-ul echilibrat recuperează parametrii adevărați, iar cel neechilibrat nu.
- **`scripts/method_g_fit.py`** (self-test 22/22):
  - Fiecare oraș e lăsat pe rând deoparte, iar statistica e `R = 1 − L(tau5)/L(affine_z)`, calculată pe tot ce e în afara fold-ului.
  - IC95 vine din bootstrap pe cadre și pe blocuri `seq_id`.
  - Verificarea R1 (rulările noi identice cu cele vechi) se tipărește înaintea oricărui fit.
  - Pe date sintetice, controlul pozitiv dă **PASS** (R 11.2 %) și cel negativ dă **FAIL** (R −3.8 %).
  - Fold-urile sunt izolate, iar rezultatul e determinist.
- **Regula D-g1** (în `coord/DECISIONS.md`, intrarea AMD-METHOD-G-01):
  - **PASS** dacă R ≥ 5 %, ambele IC95 au limita inferioară peste 0 și toate fit-urile converg. Atunci `tau5` devine calibrarea metodei.
  - **FAIL** în rest. Atunci calibrarea devine `affine_z`, iar D2a nu se declară STOP până nu se evaluează ramura F1/recall.
  - Am fixat și 6 analize de sensibilitate (cerute de audit #19), dar niciuna nu poate schimba verdictul.

`coord/BOARD.md` e actualizat: M-02 e `done` și am adăugat M-03 (`pre-declarat`). Handoff-ul e în `coord/HANDOFF/2026-12-16-claude-iter21.md`. Verificarea hash-urilor pentru `eval/` și `manifests/` trece. Nu am folosit GPU-ul, nu am atins HOLDOUT și n-am făcut push.

**Pas următor (iter #22):** de rulat `scripts/method_g_fit.py run` pe CPU. Întâi se tipărește R1, apoi verdictul D-g1, apoi rezultatul se loghează pe Forge. Viteza și memoria pe cele ~80 M celule reale nu sunt testate, din cauza R2. Dacă rularea pică din cauza lor, reparația vine într-un commit separat, fără să schimbe definiția. După aceea urmează jobul GPU care aplică `g` înghețat (F1 și recall față de SAHI, ferestre uniforme și bandă fixă la `B = N_DD`) și transferul pe DEV-real.

Faza nu e gata de audit.
