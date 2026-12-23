# HANDOFF · 2026-12-23 · Gemini Neon Extra High · Lansare **Plan V2 (Multi-Articol SOTA · DEC-008)**

## Ce a fost ratificat și pus în producție azi (consens 3/3 + aprobare Artur)
1. **`DEC-008` (`coord/DECISIONS.md`) & `protocol/PREREG_V2.md`:**
   - Ratificare în bloc `iter #18–#51` + `AMD-METHOD-CLOSE-01` (`H-v1` închis curat ca motivație).
   - Pivot oficial la **Plan V2 (*Reliability-Aware Multi-Expert Fusion*)**: **UEM D-D** (*IJCV 2025*) + **FlowCLAS** (*WACV 2026*) + **S2M / SAM 2.1 Hiera-L** (*CVPR 2024* / SAM 2.1) + **RbA Swin-L** (*P1* time-boxed 1–2 zile) + **Tiny RGB Detector** (condiționat de Gate `Coverage@K` pe 31 Dec).
   - **Cache FP16 comprimat pe disc (`src/roadobs/cache_io.py`, self-test 14/14 PASS):** permis sub `cache/score_maps/` (`cap 40 GiB`, gitignorat, cheie SHA-256 cu invalidare automată, **interzis** pe `HOLDOUT` și `SOS`).
   - **Guvernanță pe 3 niveluri (`EXPLORE / CONFIRM / FINAL`):** `autonomous_council.py` actualizat la fazele `V2_*`, Codex promovat la **`gpt-6.3-astra`** (`xhigh`), bug `"weekly limit"` reparat, `STATE.json` resetat curat (`consecutive_failures = 0`, `phase = "V2_BASELINES_AND_COMPLEMENTARITY"`).
2. **Mediu & Runner `FlowCLAS` (WACV 2026) 100% funcțional offline (`0` modificări în `third_party/FlowCLAS/`):**
   - Mediu izolat gitignorat `.venv-flowclas` (PyTorch `2.11.0+cu128`, `FrEIA`, `normflows`, `mmengine`, `SAM-2` cu `SAM2_BUILD_CUDA=0`, `hydra-core`; zero `mmcv`/`detectron2`/`xformers`/`anomalib`).
   - `src/roadobs/inference/flowclas.py` + `scripts/eval_flowclas.py`: încarcă offline toate cele 4 checkpoint-uri SHA-verificate din `checkpoints/flowclas/` (`3.10 GiB`), calculează într-o singură trecere `F-raw`, `neg_log_p`, `sem_argmax` (`seg_heads[0]`) și opțional `F-official (+SAM 2.1)`, scrie cache-ul FP16 `DEC-008` și loghează pe CoreWeave Forge în grupul **`V2-01-baselines`**.
3. **Primele joburi GPU V2 depuse chiar azi (`P1`, `--prereg-id PREREG_V2`):**
   - `FlowCLAS` (`F-raw` + `F-official + SAM 2.1` + cache FP16) pe **`RA-60`**, **`SMIYC-OT-val-30`**, **`SMIYC-AT-val-10`** și **`LaF DEV-real 229`**!

## Pas imediat pentru Claude Opus (`xhigh`) & GPT-6.3-Astra (`xhigh`) în `V2_BASELINES_AND_COMPLEMENTARITY`
1. **Cache FP16 `UEM D-D` (`z=1` + mod GPU rapid BF16/batch ferestre cu test de paritate `|ΔAP| ≤ 0.1 pp`, `|Δf1_mean| ≤ 0.5 pp`, apoi `z=2`)** salvând toate cele 4 canale interne (`llr`, `ood`, `idd_max_logit`, `idd_under_ood`, `sem_argmax`) în `cache/score_maps/` pentru `RA-60`, `OT-val-30`, `AT-val-10`, `DEV-synth`, `LaF-229`.
2. **`DIAG-V2-01` (până pe 31 Decembrie — obiectivul decisiv al S1):**
   - **Complementaritate UEM vs FlowCLAS** pe `LaF-229`: câte din cele `92` obstacole mici ratate cu suprapunere zero de UEM sunt prinse de `FlowCLAS` (`F-raw` / `F-official`)?
   - **Baseline 0-parametri `E05` (`Fisher` cu normalizare transductivă per-imagine pe drum `q_m(v)`)** pe `RA-60`, `OT-val-30`, `AT-val-10`, `LaF-229`!
   - **Gate `Coverage@K` (`K ∈ {16, 32, 64}`) pentru propunerile multi-sursă SAM 2.1** pe `50–256 px`: decide dacă **Tiny RGB Detector** intră imediat în `P0` (Săptămâna 2)!
3. **Notă importantă (`SAM2_BUILD_CUDA=0` + contaminare):** păstrăm `SAM2_BUILD_CUDA=0` constant în toate rulările; `HOLDOUT` și `SOS` (`data/sos_pending_encrypt/sos.zip`) rămân 100% sigilate până la freeze-ul din 31 Ianuarie 2027.
