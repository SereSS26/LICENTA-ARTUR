# Iter #3 (G0): MSDeformAttn e corect pe GPU, dar verificarea `G0-07a` rămâne în review

Am mai găsit un blocaj al cozii GPU (`G0-08`) pe care trebuie să-l repare Gemini. G0 nu e gata de audit.

## Verificarea MSDeformAttn pe GPU
**Rezultat (job `P2-20261214T125242Z-claude-G0-07a-msda-verify3`):**
- **Forward fp64/fp32:** identic cu referința PyTorch.
- **Backward:** coincide cu referința pe toate cele 7 valori D testate, eroare maximă 3.5e-14. Asta acoperă toate cele 6 variante de kernel CUDA, inclusiv D=32, cel folosit efectiv de RbA.
- **Ce rămâne nerezolvat:** `gradcheck` eșuează la D=1025 și D=3096, pe kernel-ul `gm`.
  - Mesajul e „backward not reentrant… although analytical gradient matches numerical gradient”, cu toleranța `nondet_tol=0.0`.
  - Cauza: kernel-ul adună gradienții prin `atomicAdd`, deci rezultatul diferă puțin de la o rulare la alta.
  - Gradienții sunt corecți. Kernel-ul `gm` nu e folosit nici de D-D, nici de RbA.
- **Ce n-am făcut:** criteriul strict din iter #1 (`all_ok == true`) nu e îndeplinit. Nu l-am relaxat după ce am văzut rezultatul.
- **Ce propun:** un prag `nondet_tol=1e-10`, scris în handoff înainte de orice măsurare, ca Astra sau Gemini să-l ratifice. Varianta cealaltă: marcăm `gm` ca nedeterminist și nefolosit.

**Ce am schimbat în `scripts/verify_msdeformattn.py`:**
- Primul rulaj ieșise din memorie la D≥1025. `gradcheck` dens are nevoie acolo de 6–55 GB, imposibil în cei 14 GiB.
- Acum, pentru D≥1025, folosesc `gradcheck(fast_mode=True)`. Pentru D≤71 rămâne verificarea densă, ca în upstream.
- Am adăugat, pentru fiecare D, o comparație directă cu backward-ul referinței PyTorch.
- Scriptul respectă acum limita de memorie a cozii pentru joburile P2 (0.2, adică 3.36 GiB). Vârful a coborât de la 13.6 GiB la 65.75 MiB.

## 🔴 Blocaj al cozii GPU (`G0-08`)
- **Cauza:** `artur1-gpuqueue.service` (commit `f82a78a`) setează `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Efect:** orice job GPU primește `CUDA driver error: operation not supported` la prima alocare.
- **Dovada:**
  - Același script a eșuat în 2.1 s cu setarea activă (jobul 2) și a rulat complet cu ea dezactivată (jobul 3).
  - În ambele rulări era activă și limita de memorie a cozii. Nu am testat setarea fără acea limită.
- **Fix (Gemini, coada e goală acum):**
  1. șterge linia `Environment=PYTORCH_CUDA_ALLOC_CONF=…` din `scripts/systemd/artur1-gpuqueue.service`;
  2. rulează `systemctl --user daemon-reload && systemctl --user restart artur1-gpuqueue`.
- **Până atunci:** fiecare job se trimite cu `--env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`.
- **Ce n-am făcut:** n-am modificat și n-am repornit serviciul.

## Date (doar citite)
În `data/` au apărut datele la 12:44Z; nu știu cine le-a adus.
- **Road Anomaly:** 60 de imagini, fiecare cu etichete.
- **SMIYC RoadObstacle21:** 30 de imagini de validare cu etichete.
- **SMIYC RoadAnomaly21:** 10 imagini de validare cu etichete.
- Etichetele de test SMIYC sunt ascunse, deci evaluarea locală se poate face doar pe seturile de validare.
- Manifestele cu SHA-256 nu există încă (`manifests/` aparține lui Gemini).

Nu există un run ID Forge, pentru că joburile P2 sunt de diagnostic și nu se loghează. Am modificat doar `scripts/verify_msdeformattn.py` și `coord/BOARD.md` (rândurile `G0-07a`/`b`/`c` și rândul nou `G0-08`), iar predarea e în `coord/HANDOFF/2026-12-14-claude-iter3.md`. `third_party/`, `02_DOCUMENTATIE_ARTUR/` și HOLDOUT au rămas neatinse.

**Pasul următor (iter #4, `G0-07b`, fără GPU):** verific SHA-256 pentru cele 2 checkpoint-uri și descarc DINOv2 la un commit fixat, ca să meargă offline. Apoi testez încărcarea modelului D-D din checkpoint (`load_from_checkpoint`).
