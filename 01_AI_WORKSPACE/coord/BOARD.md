# BOARD.md — Tabloul Live al Orchestrei (Gate G0 · Zilele 1–4)

| ID | Task | Owner | Reviewer | Status | Note |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `G0-01` | Structura 3 foldere + `AGENTS.md` + `git`/`uv`/`age` | Gemini | Claude | `done` | Finalizat 2026-12-14 |
| `G0-02` | Mediu Python 3.12 + PyTorch CUDA (SM 9.0) + `wandb` + benchmark vGPU | Gemini | Claude | `in_progress` | `uv` instalat |
| `G0-03` | Descărcare PDF-uri 20+1 articole SOTA în `02_DOCUMENTATIE_ARTUR/papers/` | Gemini | — | `pending` | Via `literature-search-arxiv` |
| `G0-04` | Infrastructură core `01_AI_WORKSPACE`: coadă GPU (`flock`), `tracking.py` (Forge), `eval/` wrapper SMIYC, `verify_hashes.py` | Claude Opus (`xhigh`) | Gemini | `pending` | Co-dezvoltat în Ziua 1 |
| `G0-05` | Clonare `third_party/`: `UEM-likelihood-ratio`, `road-anomaly-benchmark`, `RbA`, `FlowCLAS` | Gemini | Claude | `pending` | Pin pe commit SHA |
| `G0-06` | Smoke-test CoreWeave Forge (`arturseres26`) + push inițial GitHub | Gemini + Artur | Claude | `pending` | Verificare auth |
| `G0-07` | Descărcare dataset-uri (`RoadAnomaly`, `SMIYC`, `LostAndFound`, `FS-LaF`) + criptare `HOLDOUT` (`age`) | Gemini + Artur | Claude | `pending` | Zilele 2–3 |
