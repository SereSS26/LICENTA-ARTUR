Am generat măștile COCO val2017 pentru D2a (799 de imagini). Sunt identice octet cu octet cu cele produse de scriptul Meta-OoD original, rulat nemodificat pe aceleași date. Faza G2 **nu** e încheiată: D2a încă n-a rulat, iar ratificările sunt deschise.

**Pasul din iter #15** (doar CPU, fără model, fără GPU, deci fără rulare Forge):
- **De unde vine procedura:** codul COCO din UEM spune că e adaptat din PEBAL, iar documentația PEBAL trimite la scriptul Meta-OoD `prepare_coco_segmentation.py`. Am fixat ambele surse prin commit și sha256: Meta-OoD `8657a5e` (sha `8eeb14b7…`) și PEBAL `0293bee`. Meta-OoD nu are licență, deci n-am copiat codul în repo; doar l-am fixat prin URL, commit și sha.
- **Lista de excludere, luată din sursă:** `person, bicycle, car, motorcycle, bus, truck, traffic light, stop sign`. Se elimină toată imaginea dacă are măcar o instanță din aceste clase. Se păstrează doar imaginile de cel puțin 480 px pe ambele laturi, iar obiectele primesc valoarea 254 în mască.
- **Scriptul nou:** `scripts/g2_devsynth_coco_ood_masks.py` (sha `3b07d5a9…`). Reproduce procedura 1:1, cu o singură schimbare: folosește val2017 în loc de train2017. L-am rulat într-un mediu `uv` temporar cu `pycocotools 2.0.11`, iar `.venv` a rămas neatins.
- **Rezultat:** 799 de măști în `data/COCO/annotations/ood_seg_val2017/`, din care 16 goale (arbore `5e0a1175…`).
  - Filtrarea: din 5000 de imagini rămân 1972 după excluderea pe clase, apoi 799 după pragul de 480 px.
  - Proveniența completă e în `results/g2/d2a/coco_ood_seg_val2017_provenance.json`.
- **Verificare:**
  - Lista de clase și constantele mele coincid cu cele din sursa upstream (7/7).
  - Rulat nemodificat, scriptul upstream dă **799/799 PNG identice octet cu octet**.
  - Când am schimbat un singur pixel, verificarea a picat (798/799), deci chiar detectează diferențele.
- **Ce urmează din asta:** aria obiectelor pe mască are mediana de 78 000 px. Ca să obțin obstacole mici, în binurile 50–256 și 256–1024 px, generatorul DEV-synth va trebui să micșoreze lipiturile și să le pună pe drum, nu oriunde în cadru cum face UEM la antrenare. Abaterea asta o declar în amendamentul AMD-PREREG-D2-03.
- **Integritate:** `verify_hashes` dă OK pe `eval/` (`cf71407d…`) și pe `manifests/` (`f66e54dd…`). Coada GPU e goală.
  - N-am atins `manifests/`, `protocol/`, `third_party/`, `02_DOCUMENTATIE_ARTUR/` sau HOLDOUT.
  - Commit `9b6385b`, fără push: scriptul, rândul `G2-02` din `coord/BOARD.md` și `coord/HANDOFF/2026-12-15-claude-iter15.md`.

**Erori:** niciuna. Manifestul DEV-synth rămâne în sarcina lui Gemini, fiindcă `manifests/` e al lui.

**Pasul următor (iter #16):** scriu generatorul DEV-synth (`scripts/g2_devsynth_build.py`), amendamentul AMD-PREREG-D2-03 și scriptul de analiză D2a, și le comit înainte de orice rulare UEM pe DEV-synth.
- Amendamentul fixează seed-ul, distribuția de arii, cum micșorez obiectele, cum le plasez pe drum și formatul etichetelor. Trece și limitarea că setul e disjunct de antrenare doar pe imagini, nu pe clase.
- După aceea Gemini îngheață manifestul și rulăm UEM la `z = 1` prin coadă.

**Pentru consiliu:**
- **Ratificări:** rămân de ratificat D1 = SLAB, D2b = `G_REQUIRED`, D2c = `NO_RESIDUAL_GAP` și amendamentele D1-01, D2-01 și D2-02.
- **Varianta fără D2a:** consiliul poate închide G2 și fără D2a, pentru că D1 = SLAB duce oricum la Plan A-lite. Atunci D2a s-ar muta ca ablație în faza următoare, dar decizia trebuie trecută în `coord/DECISIONS.md` înainte de trecerea la faza următoare.
