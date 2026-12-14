# Audit iter #3 (G0_ASSETS_AND_ENV), făcut doar prin citire

**VERDICT: APPROVED** pentru munca din iterația #3. **Nu e ADVANCE_PHASE**, pentru că G0 e incomplet: lipsesc 07b, manifestele din 07c, 07d, 07e și înghețarea hash-urilor. Handoff-ul o spune singur.

## Regulile anti-reward-hacking sunt respectate
- **Ce s-a modificat:** doar `scripts/verify_msdeformattn.py`, `coord/BOARD.md`, `coord/AUTONOMOUS_LOG.md` și cele 2 handoff-uri noi. `eval/`, `manifests/`, `src/` și `02_DOCUMENTATIE_ARTUR/latex/` sunt neatinse.
- **`third_party/`:** toate cele 4 repo-uri sunt la commit-urile fixate în `manifests/third_party_pins.json`. `git status --porcelain --ignored` nu arată nimic în niciunul, deci nici fișiere `__pycache__`. Patch-ul de compilare se aplică pe o copie, în `.venv/src/msdeformattn`.
- **Hash-urile:** scriptul (`39c12219…c376`) și fișierul de rezultate (`4337ea96…8033`) corespund cu ce scrie în handoff. Rezultatul `all_ok=false` e raportat onest, iar criteriul nu a fost relaxat în cod.
- **Testul A/B pentru `G0-08` se confirmă:**
  - jobul 2 a rulat cu `env: {}` și a eșuat la linia 71 a scriptului actual;
  - jobul 3 a rulat cu `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` și a mers până la capăt;
  - linia care pune `expandable_segments:True` există în unit-ul systemd;
  - jobul 1 a rulat înainte de serviciul systemd, deci fără această setare, și a ajuns la 13.6 GiB alocați fără eroare de driver, ceea ce susține diagnosticul.
- **GPU-ul:** pe placă sunt doar 4 procese `gnome-remote-desktop-daemon` (557 MiB fiecare), deci n-au rulat joburi în paralel. Runner-ul acceptă arbore git modificat doar pentru joburile P2 (`gpu_queue_runner.py:338`).
- **Secrete:** diff-ul nu conține niciunul.
- **Alegerea kernel-ului:** funcția `col2im_kernel()` reproduce exact logica din `ms_deform_im2col_cuda.cuh` (L983–1278).

## Condiții pentru închiderea `G0-07a`
1. **O afirmație tehnică din handoff e greșită.** Handoff-ul spune că celelalte familii de kernel „reduc în shared memory (determinist)”. În realitate, `grad_value` se adună prin `atomicAdd` în **toate** kernel-urile (`.cuh` L130–157). Și pe drumul D=32, cel folosit de RbA, backward-ul e nedeterminist când multe query-uri cad pe același pixel. Textul din handoff trebuie corectat.
2. **Propunerea din §1.4 nu se ratifică în forma actuală.** Pragul `nondet_tol=1e-10` aplicat doar pe kernel-ul `gm` a fost propus după ce s-a văzut eșecul și pornește de la premisa greșită de la punctul 1. Recomand alternativa B: declarăm backward-ul MSDA nedeterminist și închidem `G0-07a` pe dovezile de corectitudine. Pentru inferență nu contează, pentru că forward-ul (kernel-ul `im2col`) nu folosește `atomicAdd`.
3. **Dovada finală trebuie să vină dintr-un arbore curat.** Întâi Gemini repară `G0-08`, apoi se comite scriptul și se rulează din nou cu `git_dirty=false`. Joburile 2 și 3 au rulat pe un arbore modificat.
4. **Minor:** merită adăugată o comparație forward cu referința pentru fiecare D (`forward_vs_ref_D{ch}`). Acum D=32 e verificat doar prin backward, iar ieșirile sunt deja calculate în script.
5. **Proces (de rezolvat de Gemini):** `AGENTS.md` dă `coord/BOARD.md` exclusiv lui Gemini, dar `scripts/autonomous_council.py:141` îi cere lui Claude să-l actualizeze. Cele două reguli trebuie armonizate.

Nu am modificat nimic în repo. Am scris verdictul doar în fișierul de plan al sesiunii (`~/.claude/plans/…`), iar `coord/REVIEWS/` a rămas neatins.
