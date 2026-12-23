# Plan V2 — Consens Unanim al Consiliului Tri-Agent (23 Decembrie 2026)

> [!IMPORTANT]
> **Consens 3/3 (`CONSENSUS_APPROVED`):** **GPT-6.3-Astra (`ultra`/`xhigh`)** + **Claude Opus (`xhigh`)** + **Gemini Neon (`xhigh`)**  
> **Obiectiv nou (cerința profesorului):** combinație complementară de mai multe articole SOTA + volum mare de experimente concrete pe GPU pentru cele mai bune rezultate posibile pe [CoreWeave Forge (`arturseres26-upt/roadobs-uem`)](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem), păstrând rigoarea științifică până la predarea licenței (**~15 Februarie 2027**, înghețare metodă **31 Ianuarie 2027**).

---

## 1. De ce pivotăm (valorificarea 100% a muncii din 14–19 Decembrie)

Munca din primele 51 de iterații (**32 de joburi GPU finalizate**) **nu se pierde** — devine capitolul de motivație experimentală al tezei și articolului:
1. **Reproducere exactă SOTA (`G1`):** `UEM D-D` reprodus cu `Δ = 0.00 pp` pe RoadAnomaly (`90.94% AP / 8.03% FPR95`), `93.97% AP / 66.56% f1_mean` pe `SMIYC-OT-val`, `78.26% AP / 47.35% f1_mean` pe `LaF DEV-real`.
2. **Descoperirea centrală (`D0` + `H-v1` + `DIAG-01`):**
   - **80.7% dintre obstacolele mici ratate de `UEM D-D`** (`92 / 114` pe `LaF`) au **suprapunere zero** — problema principală este lipsa de detecție (recall), nu doar pragul.
   - Zoom-ul rar pe un singur backbone (`H-v1`, `VoI`/`SAHI`/`uniform` la buget egal) a **eșuat pe date reale** (`-7.8 pp F1`, chiar și oracolul `-3.0 pp`), în ciuda câștigului de `+13.8 pp` pe sintetic (**Sim-to-Real Inversion** + pierderea medierii pe ferestre suprapuse + non-transferul calibrării sintetice `7.72× / 0.203×`).
   - În schimb, `z = 2` exhaustiv aduce un câștig real (`+3.29 pp f1_mean`, `+10.39 pp f1_75`), iar estimatorul geometric de orizont **`H-τ1c`** a trecut confirmarea (`0.704 [0.637, 0.787]`).

**Concluzie care motivează direct Planul V2:** un singur detector bazat pe un singur principiu nu poate elimina cele `92/114` ratări cu suprapunere zero și fragmentarea pe componente — este nevoie de **paradigme ortogonale + fuziune imună la drift + rafinare selectivă la nivel de obiect**.

---

## 2. Arhitectura Multi-Articol Propusă: *Reliability-Aware Multi-Expert Fusion*

Combinăm **4 articole SOTA complementare** (nu o medie naivă!) plus **module proprii antrenabile pe GPU**:

| # | Articol SOTA | Paradigmă / Backbone | Rol concret | Stare pe server |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **UEM D-D** (*IJCV 2025*) | Likelihood Ratio discriminativ (`DINOv2-B/14`) | Expert #1 + semnale interne gratuite (`ood`, `idd_max_logit`, `idd_under_ood`, `sem_argmax`) + TTA `z=2` | ✅ Reprodus & activ |
| **2** | **FlowCLAS** (*WACV 2026*) | Normalizing Flow generativ + contrastive (`Reins-DINOv2-L/14`) | Expert #2 (principiu generativ + backbone mai mare); evaluat separat `F-raw` și `F-official (+SAM2)` | ✅ Repo + toate cele **4 checkpoint-uri (`3.10 GiB`)** descărcate |
| **3** | **S2M** (*CVPR 2024*) + **SAM 2.1 Hiera-L** | Score-to-Mask (propuneri de obiecte prin prompturi) | Transformă maximele multi-sursă (UEM sub prag + FlowCLAS + dezacord) în măști precise de obiecte | ✅ Pondere `sam2.1_hiera_large.pt` deja pe disc |
| **4** | **RbA** (*ICCV 2023*, *P1 condiționat*) | Mask2Former (`Swin-L`, respingere la nivel de mască) | Expert #3 non-DINOv2 (time-box strict 1–2 zile în S4; eliminat dacă nu aduce diversitate) | Repo clonat (`third_party/RbA`) |

```mermaid
flowchart TD
    IMG["Imagine RGB nativă"] --> UEM["UEM D-D (IJCV 2025)\nDINOv2-B/14 · LR + 4 canale interne"]
    IMG --> FLOW["FlowCLAS (WACV 2026)\nReins-DINOv2-L/14 · Normalizing Flow (F-raw)"]
    IMG --> RBA["RbA Swin-L (P1 opțional)\nMask2Former · Mask Rejection"]
    IMG --> TINY["Tiny RGB Detector (P0/P1 condiționat de Coverage@K)\nCNN nativ stride 2/4 · 0.2-0.8M params"]

    UEM --> NORM["Normalizare transductivă per-imagine pe drum\nq_m(v) = (1 + #{u in R : s_m(u) >= s_m(v)}) / (1 + |R|)"]
    FLOW --> NORM
    RBA --> NORM

    NORM --> FISHER["Baseline 0-parametri: Fuziune Fisher\nS_Fisher = -sum log q_m(v)"]
    NORM --> GATE["Nivel 1 (Antrenat GPU): Pixel Gating CNN (<50k params)\nfolosește dezacordul |q_U - q_F| + context 7x7/31x31 + canale UEM"]

    GATE --> PROP["Nivel 2: Propuneri Multi-Sursă (K in {16, 32, 64})\nMaxime UEM sub prag + FlowCLAS + dezacord + Tiny RGB"]
    TINY --> PROP
    PROP --> SAM["SAM 2.1 Hiera-L (principiul S2M)\nMăști candidate de obiecte"]

    SAM --> META["Nivel 3 (Contribuție centrală H2 · Antrenat GPU):\nMask-Utility Meta-Scorer MLP (48->64->32->3)\nprezice (p+, p0, p-) cu geometrie H-tau1c + consens experți"]
    GATE --> RES["Corecție reziduală continuă:\nS(x) = D(x) + lambda * sum(q_j (p_j+ - p_j-)) / (1 + sum q_j)"]
    META --> RES

    RES --> EVAL["Evaluator oficial SMIYC înghețat (eval/smiyc_wrapper.py)\nAP · FPR95 · f1_mean · sIoU_gt · PPV · Recall 50-256px"]
```

### Contribuțiile tehnice cheie care rezolvă problemele descoperite în `DIAG-01`
1. **Normalizare transductivă per-imagine pe drum `q_m(v)` (zero-GT):** elimină drift-ul de scară synth→real (`7.72× / 0.203×`) atât pentru baseline-ul **0-parametri (`Fisher`)**, cât și ca intrare pentru modulele antrenabile GPU — **zero fitare pe `LaF`!**
2. **Nivel 1 — Reliability-Aware Pixel Gating (`<50k` parametri, antrenat GPU):** folosește dezacordul dintre expertul discriminativ (`UEM`) și cel generativ (`FlowCLAS`) + context local (`7×7`, `31×31`) + componentele interne `UEM`.
3. **Nivel 2 — Propuneri Multi-Sursă + Gate `Coverage@K` (31 Decembrie):** verificăm direct câte dintre cele `92` obstacole ratate de `UEM` sunt acoperite de propunerile `UEM + FlowCLAS + SAM 2.1`. Dacă `Coverage@K` pe `50–256 px` are gol real (din cauza patch-urilor `14×14` din DINOv2), promovăm imediat în `P0` un **Tiny RGB Obstacle Detector** (`0.2–0.8M` parametri la stride `2/4`).
4. **Nivel 3 (Ipoteza centrală de articol `H2`) — SAM 2.1 Mask-Utility Meta-Scorer (`p+, p0, p-`, antrenat GPU):** în loc de uniformizarea oarbă din FlowCLAS oficial, un MLP compact decide pentru fiecare mască SAM dacă **amplifică** (`p+`), **se abține** (`p0`) sau **suprimă o alarmă falsă** (`p-`), aplicând o corecție reziduală continuă care păstrează ordonarea fină (`AP`/`FPR95`) și ridică `f1_mean` / `sIoU_gt` / `PPV`.
5. **Kill-gate strict:** fiecare modul antrenat pe GPU (`Cityscapes train + COCO` cu blending realist 50–256 px și negative reale) trebuie să bată baseline-ul `Fisher` (0 parametri) cu marjă pre-declarată; ce nu ajută iese curat prin ablații!

---

## 3. Accelerare 5–10× pe GPU + Guvernanță Anti-Birocrație

### Pârghii de viteză (`DEC-008`)
- **Cache FP16 comprimat pe disc (`cache/`, max `40 GiB` din `237 GiB` liberi, gitignorat, NICIODATĂ pentru `HOLDOUT`/`SOS`):** fiecare expert (`UEM`, `FlowCLAS`, `SAM2`, `RbA`) rulează **o singură dată** per split pe GPU (`14.0 GiB` VRAM, secvențial — niciodată două modele simultan în VRAM), cu cheie SHA-256 (`ckpt + manifest + preproc + git_sha`). Apoi rulăm **zeci de experimente de fuziune, meta-scorer și ablații în minute**!
- **Mod GPU rapid (BF16 + batching ferestre):** activat doar după test de paritate strict (`|ΔAP| ≤ 0.1 pp`, `|Δf1_mean| ≤ 0.5 pp` pe `RA-60` + `30` cadre `LaF`), estimat **3–6× mai rapid**.
- **Mediu izolat `.venv-flowclas`:** doar pachetele minime pure-Python (`FrEIA`, `normflows`, `mmengine`, `SAM2_BUILD_CUDA=0`, `hydra-core`) — auditul nostru a confirmat că **NU** trebuie compilate `mmcv`/`detectron2`/`xformers`!
- **Orchestrator `autonomous_council.py` actualizat:** trecem Codex la **`gpt-6.3-astra`** (`xhigh` / `ultra`), reparăm bug-ul `"weekly limit"` și schimbăm prompt-ul de fază către **`V2_MULTI_EXPERT`**.

### Guvernanță pe 3 niveluri (fără blocajul din `iter #20–#51`)
| Nivel | Reguli | Pe ce date |
| :--- | :--- | :--- |
| **`EXPLORE`** | Zero micro-amendamente per commit; arbore git curat, tag Forge `explore`, audit **GPT-6.3-Astra** per campanie/zi | `TRAIN` (`Cityscapes train + COCO`) & `DEV-synth` |
| **`CONFIRM`** | 1 singură preînregistrare `PREREG_V2.md` + hash configurație înainte de rulare; buget controlat (**9 configurații `LaF-229` rămase**) | `LaF DEV-real` (`229` + verificare `1030`), `SMIYC-OT-val`, `SMIYC-AT-val` |
| **`FINAL`** | O singură deschidere după freeze (**31 Ianuarie**), cu parola lui Artur; **zero** modificări după deschidere | **`SOS` (`1.129` cadre, 100% curat!)** + **`HOLDOUT`** (`LaF-NoKnown` + `FS-LaF`) |

> [!WARNING]
> **Transparență critică descoperită în auditul binar al checkpoint-urilor:**
> - `FlowCLAS` (`best_cityscapes.ckpt`, `epoch=284, step=53010`) a fost selectat upstream pe **`FS-LaF` / `RoadAnomaly`**, iar `UEM` (`step=1500`) pe `RoadAnomaly`.
> - De aceea, **`SOS` (`Street Obstacle Sequences`, 20 secvențe / 1.129 cadre, deja descărcat în `data/sos_pending_encrypt/sos.zip`)** + cadrele ne-suprapuse din **`LaF-NoKnown`** reprezintă validarea externă 100% curată; `RA-60` și `FS-LaF` se raportează transparent cu nota de selecție upstream.

---

## 4. Matricea de 32 Experimente & Calendar (24 Decembrie – 14 Februarie)

Organizare curată pe [CoreWeave Forge](https://forge.coreweave.com/wandb/arturseres26-upt/roadobs-uem): `V2-01-baselines` → `V2-10-final`.

| Săptămână | Prioritate | Experimente concrete pe GPU (`E01`–`E32`) | Decizie / Livrabil pe Forge |
| :--- | :---: | :--- | :--- |
| **S1 (24–31 Dec)** | **`P0`** | Ratificare `CLOSE-01` + `DEC-008` + `PREREG_V2` · `.venv-flowclas` · **`E01–E03`** (`UEM` rapid+`z=2`, `FlowCLAS raw`, `FlowCLAS official + SAM2`) · **`DIAG-V2-01`** (complementaritate UEM vs FlowCLAS pe cele 92 ratări + **`Coverage@K` SAM2** + **`E05` Fisher 0-param**) | **Gate 31 Dec:** măsurăm exact câștigul recuperabil + decidem dacă **Tiny RGB Detector** urcă în `P0` (S2)! Primele **8–10 rulări** noi live pe Forge! |
| **S2 (1–7 Ian)** | **`P0`** | **`E06–E12`** (fuziune transductivă Fisher vs max/min/logistic vs **Pixel Gating CNN `<50k`** antrenat GPU cu dezacord `|q_U - q_F|` + canale interne UEM) · **`E25–E28`** (*Tiny RGB Detector* dacă Gate 31 Dec arată gol pe `50–256 px`) | Primele modele antrenate GPU vs baseline-ul Fisher (kill-gate strict) |
| **S3 (8–14 Ian)** | **`P0`** | **`E13–E24`** (propuneri SAM2 multi-sursă `K ∈ {16, 32, 64}` + **Meta-Scorer MLP `p+, p0, p-`** antrenat GPU cu hard-negative mining + geometrie `H-τ1c` + corecție reziduală continuă) | Verificarea ipotezei centrale **`H2`** cu 3 seed-uri |
| **S4–S5 (15–31 Ian)** | **`P1`** | **`E04, E29, E30`** (`RbA Swin-L`, time-box 1–2 zile) · **`E31–E32`** (variantă `Efficient` / distilare) · Evaluarea celor 9 configurații pe `LaF-229` + robustețe `LaF-1030` + `OT-val`/`AT-val` + profilare latență `ABAB` (varianta **Full** + **Efficient**) | **FREEZE complet al metodei, ponderilor și pragurilor pe 31 Ianuarie** |
| **S6–S7 (1–14 Feb)** | **`FINAL`** | Decriptare `HOLDOUT` + `SOS` de către Artur → **o singură evaluare finală pereche** (`bootstrap` 2.000 replici pe secvențe) → export tabele LaTeX, grafice Pareto și studii de caz vizuale | Rezultate finale oarbe pentru predarea licenței și redactarea articolului |

### Ținte inginerești pe `LaF-229` (reper de cercetare, nu garanție)
| Metrică | `UEM D-D` curent | Țintă inițială | Țintă ambițioasă |
| :--- | --: | --: | --: |
| **`AP` ↑** | `78.26%` | `≥ 80.26%` | `≥ 83.26%` |
| **`FPR95` ↓** | `1.19%` | `≤ 1.19%` | `≤ 0.90%` |
| **`f1_mean` ↑** | `47.35%` | `≥ 50.35%` | `≥ 54.35%` |
| **`sIoU_gt` ↑** | `40.29%` | `≥ 43.29%` | `≥ 46.29%` |
| **`Recall 50–256 px` ↑** | `22.20%` | `≥ 27.20%` | `≥ 32.20%` |

---

## 5. Decizii cerute lui Artur pentru a porni execuția imediat

1. **Aprobi Planul V2** (închidere `H-v1` ca motivație + arhitectura multi-articol `UEM + FlowCLAS + S2M/SAM2 + Meta-Scorer GPU + RbA/Tiny RGB condiționat` + guvernanță pe 3 niveluri + cache FP16 `DEC-008` + actualizare `autonomous_council.py` cu **GPT-6.3-Astra**)?
2. **Reautentificare Claude Code (~10 secunde, critic înainte de 26 Decembrie):** Claude CLI avertizează că login-ul expiră cel târziu pe `2026-12-26`; rulează `claude setup-token` (sau `claude auth login`) ca serviciul 24/7 să nu se oprească de Crăciun.
3. **Sigilare opțională `T-06` (`SOS`, 3.2 GB):** vrei să sigilezi acum `data/sos_pending_encrypt/sos.zip` cu `age` (exact ca `HOLDOUT`) ca să rămână 100% orb până în Februarie?
