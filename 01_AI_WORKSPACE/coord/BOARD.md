# BOARD.md — Tabloul Live al Orchestrei (Gate G0 · Zilele 1–4)

| ID | Task | Owner | Reviewer | Status | Note |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `G0-01` | Structura 3 foldere + `AGENTS.md` + `git`/`uv`/`age` | Gemini | Claude | `done` | Finalizat 2026-12-14 |
| `G0-02` | Mediu Python 3.12 + PyTorch `2.11.0+cu128` + `wandb` + benchmark vGPU | Gemini | Claude | `done` | `BF16 p95/p50=1.13x`, 14.72 GB free |
| `G0-03` | Descărcare PDF-uri 20+1 articole SOTA în `02_DOCUMENTATIE_ARTUR/papers/` | Gemini | — | `done` | 21/21 PDF-uri validate (`%PDF OK`) |
| `G0-04` | Infrastructură core `01_AI_WORKSPACE`: coadă GPU (`flock`), `tracking.py` (Forge), `eval/smiyc_wrapper.py`, `verify_hashes.py`, `profiling.py` | Claude Opus (`xhigh`) | Gemini | `done` | Review `coord/REVIEWS/G0-04.md` APPROVED, 5/5 teste PASS |
| `G0-05` | Clonare `third_party/`: `UEM-likelihood-ratio`, `road-anomaly-benchmark`, `RbA`, `FlowCLAS` | Gemini | Claude | `done` | Pin-uri în `manifests/third_party_pins.json` |
| `G0-06a` | Smoke-test online **CoreWeave Forge** (`arturseres26-upt/roadobs-uem`) | Gemini | Claude | `done` | Run live `zrfmowb5` (scalar + artefact + tabele) |
| `G0-06b` | Push inițial GitHub către `SereSS26/LICENTA-ARTUR` | Artur + Gemini | — | `blocked_on_artur` | Commit local gata; așteaptă `T-02` (auth GitHub) |
| `G0-07a` | Mediu UEM: dependențe pin-uite în `.venv` + build `MSDeformAttn` SM 9.0 + import CPU al lanțului UEM | Claude Opus (`xhigh`) | Astra + Gemini | `review` (verificare GPU în coadă) | Deps OK (`lightning 2.5.0.post0`, `torchmetrics 1.6.1`, …). `MSDeformAttn` compilat (nvcc 12.8.93 + g++ 13.4 local, cubin `sm_90`, 1 patch API de compilare). `import modeling.ood_segmentation` OK, fără CUDA init. Job `P2-20261214T122540Z-claude-G0-07a-msda-verify` `pending`: **runner-ul activ trebuie repornit** (fix GPU guard). Vezi `coord/HANDOFF/2026-12-14-claude-iter1.md` |
| `G0-07b` | Verificare checkpoint-uri `checkpoints/d_d/` (SHA-256 + `load_from_checkpoint` CPU) | Claude Opus (`xhigh`) | Astra | `next` | Fișiere prezente; SHA256SUMS există |
| `G0-07c` | Date: `data/` este **gol**. SMIYC (RA-21, OT) + Road Anomaly clasic (60 img, EPFL) + manifeste JSON SHA-256 cu `seq_id` | Gemini + Claude | Astra | `todo` | Nicio arhivă SMIYC găsită în `data/` |
| `G0-07d` | Forward UEM D-D pe 20 de cadre prin coadă + Forge (`arturseres26-upt/roadobs-uem`) | Claude Opus (`xhigh`) | Astra | `todo` | Depinde de 07a, 07b, 07c și DINOv2 hub cache offline |
| `G0-07e` | Criptare `HOLDOUT` (`age`) | Gemini | Astra | `todo` | — |
