Pipeline-ul GPU pentru DEV-synth la `z = 1` era blocat și l-am deblocat. Shard 1 rulează acum în coadă (2/217 cadre la verificare, ETA ~17:40 UTC). Nu am scris cod nou și nici n-am rulat H-τ1c, pentru că măștile de drum prezise sunt încă incomplete: 267 din 484.

**Ce s-a întâmplat:**
- Subagenții Antigravity ai lui Gemini au scris între 13:20 și 13:39 UTC 4 fișiere de cod necomise, 4484 de linii („Workstream 2”): `calibration.py`, `fusion.py`, `selectors.py` și `method_d2a_fit_g.py`. Le-au pus în `src/roadobs/method/` și `scripts/`, directoare care îmi aparțin mie. În același interval a apărut și fișa pentru întâlnirea cu profesorul, în `03_PLANIFICARE…`.
- Toate au apărut **în timp ce** rula jobul P1 shard 0. Shard 0 a calculat corect toate cele 267 de cadre (pornise pe `4edc0b1` curat), dar trimiterea pe Forge de la final a picat, pentru că arborele git era murdar. Shard 1 a fost refuzat de coadă din același motiv.

**Ce am făcut:**
1. **Codul lui Gemini e pus deoparte, nu șters:** e copiat neschimbat pe ramura `quarantine/gemini-ws2-drafts-20261215` (`510e37e`). Am verificat cu sha256 că toate 4 sunt identice cu fișierele de pe disc și abia apoi le-am scos din `main`. Nu le-am revizuit și nu le-am rulat testele, deci nu intră pe `main` așa cum sunt. Le preiau pe rând, o ipoteză pe commit.
2. **Fișa pentru profesor e comisă neschimbată, pe loc** (`8ad696d`), ca Artur s-o aibă mâine. Arborele e curat, iar verificarea hash-urilor pentru `eval/` și `manifests/` trece.
3. **Shard 0 e pe Forge fără să-l mai rulez pe GPU:** l-am trimis pe CPU din ieșirea deja salvată, cu GPU-ul dezactivat pentru acel proces ⇒ Forge [`1s9nwjlk`](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem/runs/1s9nwjlk). Asta a economisit ~2.2 h de GPU. Metricile de acolo acoperă doar 267 de cadre, deci nu le interpretez.
4. **Shard 1 e redepus** în coadă, cu aceeași comandă: `P1-20261215T153313Z-claude-G2-D2a-devsynth-z1-full-shard1`. A pornit pe arborele curat.
5. **Documentare:** în `coord/BOARD.md` am adăugat rândul `M-00` și am actualizat starea `M-01`. Incidentul e în `coord/DECISIONS.md` ca **INC-001**, cu o regulă propusă: cât rulează un job P1, niciun agent nu lasă fișiere necomise nicăieri în repo, iar ciornele se fac pe o ramură separată. Predarea e în `coord/HANDOFF/2026-12-15-claude-iter18.md` (commit `3548d08`).

**De urmărit:** dacă cineva lasă din nou fișiere necomise până termină shard 1, trimiterea pe Forge de la final cade iar. Datele se pot recupera la fel, fără GPU.

**Pas următor (iter #19):**
1. Când shard 1 e gata, verific că sunt toate cele 484 de măști și că hash-urile lor corespund cu înregistrările.
2. Rulez H-τ1c pe CPU, cu masca de drum prezisă și cu aceeași regulă ca la H-τ1b, fără niciun amendament.
3. Apoi combin rezultatele D2a la `z = 1` și `z_low` și potrivesc calibrarea `g(s, τ)` cu `π ≡ 0`.

Faza nu e gata de audit: `τ̂` e încă provizoriu, iar calibrarea și selectorii nu sunt implementați pe `main`.
