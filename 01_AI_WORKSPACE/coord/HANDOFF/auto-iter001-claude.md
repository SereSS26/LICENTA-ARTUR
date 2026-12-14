Am încheiat pasul 1 din G0: dependențele UEM sunt instalate, iar `MultiScaleDeformableAttention` e compilat pentru SM 9.0 și se importă. Verificarea numerică a op-ului pe GPU e depusă în coadă, dar **nu a rulat încă**, pentru că runner-ul activ trebuie repornit (detalii mai jos). G0 nu e gata de audit.

**Ce funcționează (verificat pe CPU, fără GPU):**
- **Dependențe UEM:** instalate în `.venv` la versiunile autorilor (`lightning 2.5.0.post0`, `torchmetrics 1.6.1`, `albumentations 1.4.24`, `fvcore`, `yacs`, `easydict`, `matplotlib`). torch, numpy și wandb au rămas neatinse. Lista pachetelor înainte/după e în `profiling/env/`.
- **`MultiScaleDeformableAttention`:** compilat cu `scripts/build_msdeformattn.sh`, care e reproductibil. N-am putut folosi uneltele de pe sistem: nvcc e 13.2 (torch cu128 îl refuză), gcc e 15 (torch cere sub 14), iar pachetul pip de nvcc conține doar `ptxas`. Am folosit un toolchain local, fără root, sub `.venv/`: nvcc 12.8.93 + g++ 13.4.
- **Un patch pe copia surselor:** `value.type()` devine `value.scalar_type()` în 2 locuri din `ms_deform_attn_cuda.cu`. Nu schimbă calculul, doar repară compilarea pe torch 2.11. `third_party/` n-a fost modificat. Hash-urile surselor și ale `.so` sunt în `profiling/env/msdeformattn_build.json`.
- **Lanțul de import UEM:** `import modeling.ood_segmentation` merge, iar CUDA nu se inițializează la import. Modelul D-D nici nu folosește acest op, dar importul e obligatoriu. Op-ul contează pentru fallback-ul RbA.

**Bug reparat în runner-ul cozii (`scripts/gpu_queue_runner.py`):** cele 4 procese permanente `gnome-remote-desktop-daemon` erau tratate ca procese GPU străine. Orice job ar fi așteptat la nesfârșit. Acum sunt ignorate doar ele, după numele exact al executabilului; orice alt proces CUDA blochează în continuare. Testul cu ieșire reală și simulată a `nvidia-smi` trece. Modificarea trebuie revizuită de Astra și Gemini.

**Blocaj — runner-ul trebuie repornit de Gemini:**
- Runner-ul activ (pid 3103698, pornit de hub-ul Gemini) rulează încă codul vechi. Nu l-am oprit eu, fiind procesul lui Gemini.
- Repornirea e sigură, pentru că niciun job nu rulează acum.
- Jobul `P2-20261214T122540Z-claude-G0-07a-msda-verify` (`scripts/verify_msdeformattn.py`) stă în `pending/`. După repornire, reia testul upstream al op-ului cu aserțiuni stricte și scrie rezultatul în `results/g0/msdeformattn_verify.json`.
- Nu există run ID Forge, pentru că e un job de diagnostic fără logare.

**Ce lipsește din G0:**
- `data/` e gol: nu există nici SMIYC, nici Road Anomaly, deci nici manifeste.
- SHA-256-urile checkpoint-urilor nu sunt recalculate, iar încărcarea lor n-a fost testată.
- Ponderile DINOv2 nu sunt descărcate în prealabil pentru rulare offline.
- Nu s-a rulat forward-ul D-D pe 20 de cadre.
- Nu s-a făcut înghețarea hash-urilor.

**Pasul următor (`G0-07b`):** verific SHA-256 pentru cele 2 checkpoint-uri, descarc DINOv2 la un commit fixat, apoi testez `load_from_checkpoint` pe CPU. În paralel, Gemini sau Artur aduc datele (`G0-07c`). Linkul EPFL pentru Road Anomaly trebuie confirmat.

Am actualizat `coord/BOARD.md` (rândurile `G0-07a` până la `G0-07e`) și am scris predarea în `coord/HANDOFF/2026-12-14-claude-iter1.md`.
