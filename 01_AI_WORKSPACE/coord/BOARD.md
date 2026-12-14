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
| `G0-07` | Mediu UEM (dep. Lightning + compilare `MSDeformAttn` SM 9.0) + descărcare dataset-uri (`RA`, `SMIYC`, `L&F`, `FS-LaF`) + criptare `HOLDOUT` | Gemini + Claude | — | `next` | Ziua 2 |
