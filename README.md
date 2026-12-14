# LICENTA-ARTUR — Segmentare Semantică SOTA pentru Obstacole Mici pe Carosabil

Repository oficial al lucrării de licență și al articolului științific (**2026–2027**), dezvoltat printr-o orchestră de agenți AI (**Gemini Neon High** + **Claude Opus Extra High**, cu audit opțional **GPT-6.2-Astra**).

## Structura proiectului (3 foldere principale)

1. **`01_AI_WORKSPACE/`** — Spațiul de lucru al agenților AI (cod sursă, reproduceri SOTA, infrastructură GPU, evaluare imutabilă SMIYC, integrare CoreWeave Forge / `wandb`, jurnale `coord/`). Studentul intervine aici doar rar (la merge-uri pe `main` și gate-uri).
2. **`02_DOCUMENTATIE_ARTUR/`** — Spațiul exclusiv al studentului pentru **documentația scrisă 100% manual (fără AI)**: PDF-urile celor 20+1 articole SOTA (`papers/`) și proiectul LaTeX cu fișiere-șablon goale + bibliografie verificată (`latex/`).
3. **`03_PLANIFICARE_SI_SARCINI_ARTUR/`** — Planul de consens pe 60 de zile (`PLAN_CONSENS_60_ZILE.md`), lista de citire (`LISTA_20_ARTICOLE.md`) și lista vie de sarcini manuale ale studentului (`SARCINI_ARTUR.md`).

## Rezultate & Monitorizare Live
- **CoreWeave Forge (Weights & Biases):** `https://forge.coreweave.com/profile/arturseres26/projects`
- **GitHub:** `https://github.com/SereSS26/LICENTA-ARTUR`
- **Articol Central:** **UEM** (*A Likelihood Ratio-Based Approach to Segmenting Unknown Objects*, [arXiv:2409.06424](https://arxiv.org/abs/2409.06424), IJCV 2025) + validare de generalitate 2026 pe **FlowCLAS** (WACV 2026).
- **Principiu Științific Unic:** `τ-LR + VoI` (*Scale-Calibrated Value-of-Information Resolution Allocation* peste `UEM D-D` înghețat).
