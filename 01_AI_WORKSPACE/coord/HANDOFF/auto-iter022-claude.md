Am rulat fit-ul H-g1 pe CPU. Regula pre-declarată D-g1 dă **FAIL**: calibrarea care depinde de τ (`tau5`) iese mai slabă decât calibrarea simplă pe scară (`affine_z`).

**Rulare:** pornită din `49e55df` curat, cu scriptul fixat în iter #21 (sha `d2c64f1e…`), fără nicio modificare. A durat 4 min 11 s și a ocupat cel mult 10.1 GB RAM. Toate fit-urile au convers. Run-ul e pe Forge: [`342o6z5j`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/342o6z5j).

**Rezultat:**
- Pierderea pe datele ținute deoparte: `affine_z` 0.03937, `tau5` 0.03988.
- **R = −1.30 %**, cu IC95 pe cadre [−1.69, −0.88] % și pe secvențe [−1.58, −1.04] %. Pragul de trecere era R ≥ 5 %.
- `tau5` pierde în toate cele 3 orașe și în toate cele 6 analize informative, inclusiv cu orizontul luat din drumul real (−1.16 %). Deci rezultatul nu vine din erorile de estimare a orizontului.
- Când adaug termenii în τ peste calibrarea pe scară (`tau5_z` față de `affine_z`), câștigul e doar +0.08 %. Pe log-loss, τ aproape că nu mai aduce informație de calibrare în interiorul unei scări.
- **Ce rezultă, conform regulii:** calibrarea metodei devine `affine_z`, adică `g0 = e^{a_z}·s + b_z`, cu `a = (−0.529, −0.407)` și `b = (4.275, 3.936)` pentru cele două scări. τ rămâne doar în selector și în bandă. D2a nu e oprit, pentru că ramura F1/recall n-a fost încă evaluată.

**Verificarea de regresie (R1) a ieșit `false` și pe Forge, dar e o alarmă falsă.** Un singur cadru, `lindau_000034_000019_dsv1`, nu are niciun pixel de obstacol, deci AP-ul lui e NaN atât în rularea veche, cât și în cea nouă. În Python, NaN nu e egal cu NaN, așa că a fost marcat ca diferit. Comparate corect, rulările sunt identice pe 484/484 cadre la ambele scări. R1 doar se raportează și nu schimbă verdictul. Repar comparatorul într-un commit separat.

**Ce am comis:** `4993c99`, doar în `coord/`:
- `DECISIONS.md`: intrarea RES-METHOD-G-01;
- `BOARD.md`: M-03 trece în `review`;
- handoff-ul `coord/HANDOFF/2026-12-16-claude-iter22.md`.

Hash-urile pentru `eval/` și `manifests/` trec. N-am folosit GPU-ul, n-am atins HOLDOUT, `third_party/` sau `02_DOCUMENTATIE_ARTUR/` și n-am făcut push.

**Pas următor (iter #23):**
1. Comit definiția ramurii F1/recall din PREREG §D2a înainte de jobul GPU. Trebuie fixat acum dacă se testează `tau5` sau `tau5_z` față de scorul brut, la același număr de alarme false pe cadru. La o singură scară, `affine_z` nu schimbă ordinea scorurilor, deci n-are cum să schimbe F1.
2. Separat, repar comparatorul R1 și fac reparațiile amânate din iter #20.
3. Comparațiile cu SAHI, ferestrele uniforme și banda fixă la `B = N_DD` folosesc de acum `g = affine_z`.

Faza nu e gata de audit.
