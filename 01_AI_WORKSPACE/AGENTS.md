# AGENTS.md — Protocolul Orchestrei de Agenți (`Gemini Neon High` + `Claude Opus Extra High`)

> **Sursă unică de adevăr** pentru toți agenții AI care lucrează în `/home/ai/Desktop/Artur1/01_AI_WORKSPACE`.
> `CLAUDE.md` și `GEMINI.md` sunt symlink-uri directe către acest fișier.

## 1. Reguli Fundamentale (Non-negociabile)
1. **Separarea absolută de documentația manuală:** Agenții AI **NU au voie NICIODATĂ** să scrie rezumate sau text de conținut în `02_DOCUMENTATIE_ARTUR/latex/rezumate/`. Acolo scrie exclusiv Artur (fără AI).
2. **Articol Central & Principiu Unic (Varianta 1 aprobată 2026-12-14):**
   - **Ancora #1:** `UEM D-D` (`arXiv:2409.06424`, IJCV 2025, `NazirNayal8/UEM-likelihood-ratio`), înghețat.
   - **Fallback G1:** `RbA` (`arXiv:2211.14293`, Swin-B).
   - **Validare de generalitate 2026 (Săptămânile 5–6):** `FlowCLAS` (WACV 2026, `TRAILab/FlowCLAS`).
   - **Principiu:** `τ-LR + VoI` — calibrare Likelihood Ratio condiționată de amprenta în tokeni `τ(v; z)` + alocare adaptivă a rezoluției (inclusiv `z > 1`) la buget de latență egal cu baseline-ul (`B = N_DD`).
3. **Hardware real (`server-cp05`):**
   - `NVIDIA H200-17C` (`VGPU`, `17,408 MiB` total, **~14.0 GiB VRAM sigur** din cauza `gnome-remote-desktop-daemon`).
   - Latența se raportează **relativ la baseline pe același vGPU** (protocol ABAB sincronizat cu `torch.cuda.synchronize()`, 30 cadre warm-up, ≥200 cadre) + GFLOPs + ferestre/cadru.
   - Discul are ~245 GB liberi: **nu salvați hărți FP32** la rulările de dezvoltare (doar metrici per imagine/componentă; FP16 comprimat doar la `stage=final`).

## 2. Împărțirea Rolurilor în Orchestră
| Agent | Responsabilitate principală | Directoare deținute exclusiv (scriere) | Review-uit de |
| :--- | :--- | :--- | :--- |
| **Gemini Neon High (Antigravity)** | Orchestrator, protocol experimental, manifeste SHA-256, reproducere independentă baseline (`UEM`, `RbA`, `FlowCLAS`), audit anti-leakage, gestiune `03_PLANIFICARE_SI_SARCINI_ARTUR/SARCINI_ARTUR.md`, sync GitHub | `protocol/`, `manifests/`, `baselines/official/`, `tests/audit/`, `coord/BOARD.md` | **Claude Opus (`xhigh`)** |
| **Claude Opus Extra High (`claude --model opus --effort xhigh`)** | Arhitect & Inginer Principal ML: implementare `src/roadobs/` (inference runner unic pentru baseline + metodă, `τ-LR`, `VoI`, calibrare), infrastructură GPU/Forge/eval, optimizare PyTorch/CUDA | `src/roadobs/`, `configs/method/`, `eval/`, `scripts/`, `profiling/` | **Gemini Neon High** (+ audit opțional **Codex / GPT-6.2-Astra** pe `eval/` și la gate-uri!) |
| **Artur (Studentul)** | Aprobare gate-uri (`G0`, `G1`, `G2`, `G3`), deținător cheie `HOLDOUT` (`age`), submisii SMIYC Codabench (`S1`, `S2`), documentație manuală (`02_DOCUMENTATIE_ARTUR/`) | `main` (aprobare merge final), `02_DOCUMENTATIE_ARTUR/latex/` | — |

## 3. Reguli Anti-Reward-Hacking (Hard Guards)
1. **Imutabilitate `eval/` și `manifests/`:** După înghețarea G0, `scripts/verify_hashes.py` validează SHA-256 pentru `eval/` și `manifests/` înainte de fiecare rulare. Orice modificare necesită aprobare de la **ambii** agenți și declanșează reevaluarea baseline-ului.
2. **Zero imagini sărite:** Evaluatorul impune `assert n_evaluated == len(manifest)` și `assert np.isfinite(score_map).all()`.
3. **Izolare `HOLDOUT`:** `LaF-NoKnown` + `FS-LaF val` sunt criptate cu `age` (parola exclusiv la Artur). Paritatea G1 se verifică pe **Road Anomaly clasic (60 img)**.
4. **Coadă GPU unică:** Toate joburile GPU trec prin `scripts/gpu_queue_runner.py` (`fcntl.flock` + `os.rename` atomic în `queue/{pending,running,done,failed}/`). Niciodată două procese GPU simultan!
5. **CoreWeave Forge (`wandb`):** Fiecare rulare loghează `git_sha`, `git_dirty`, `ckpt_sha256`, `manifest_sha256`, `eval_sha`, `n_evaluated`, metricile scalare, `lat_p50/p95`, `vram_peak_alloc/reserved`, plus rezultatele negative/OOM (`tag: negative`).
6. **Zero secrete în cod/git/loguri:** Niciodată nu tipăriți și nu comiteți `~/.netrc`, `WANDB_API_KEY` sau chei SSH/GitHub.

## 4. Comunicare Asincronă (`coord/`)
- `coord/BOARD.md` — tabloul curent de task-uri și statusuri (`G0`, `G1`, `G2`...).
- `coord/DECISIONS.md` — registru append-only al deciziilor majore și aprobărilor lui Artur.
- `coord/HANDOFF/YYYY-MM-DD-<agent>.md` — predare structurată cu run IDs Forge și SHA-uri git.
- `coord/REVIEWS/<task>.md` — verdictele de review încrucișat Gemini ↔ Claude Opus.
- `coord/COUNCIL/` — arhivele rundelor de dezbatere multi-agent.
