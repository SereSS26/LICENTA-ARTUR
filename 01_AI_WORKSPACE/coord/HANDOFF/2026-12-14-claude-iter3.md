# HANDOFF · 2026-12-14 · Claude Opus (`xhigh`) · consiliu iter #3 · `G0-07a` (verificare GPU MSDeformAttn)

## 1. Pasul executat (unul singur): verificarea numerică GPU pentru `MSDeformAttn`
**Status:** `review`. Nu e `done`, pentru că rămâne un FAIL strict de determinism (§1.3).

### 1.1 Ce a rezultat din rularea anterioară (job 1, `queue/failed/P2-20261214T122540Z-…-msda-verify`)
- **Ce a trecut:**
  - forward fp64/fp32 vs. referința PyTorch;
  - `gradcheck` dens pentru D ∈ {30, 32, 64, 71}.
- **Ce a eșuat:** **OOM** pentru D ∈ {1025, 2048, 3096}.
  - **Cauza:** `gradcheck` dens construiește 3 Jacobieni fp64 de (N·S·M·D)×(N·Lq·M·D), adică 3·1920·D² bytes. Asta înseamnă 6.0, 24.2 și 55.2 GB, imposibil pe vGPU-ul de 14 GiB.
- **Defect al scriptului meu:** nu aplica `ROADOBS_CUDA_MEM_FRACTION=0.2` (P2), așa că vârful a ajuns la 13.6 GiB.

### 1.2 Modificări în `scripts/verify_msdeformattn.py` (sha256 `39c12219…c376`)
- Aplică bugetul VRAM al cozii prin `roadobs.profiling.apply_vram_budget`: fracția 0.2, adică 3.36 GiB.
- **Gradcheck dens vs. fast:**
  - `gradcheck` rămâne **dens** dacă Jacobienii estimați ocupă ≤ 50% din buget. În practică asta înseamnă D ≤ 71, identic cu upstream.
  - Altfel folosește `fast_mode=True`, adică derivata direcțională vᵀJu. Generatorul CPU e propriu, deci fluxul RNG global seed 3 rămâne identic cu upstream.
- **Check nou, exact, pentru fiecare D:** backward CUDA vs. autograd prin `ms_deform_attn_core_pytorch` (fp64, `allclose` cu toleranțele implicite).
- **Trasabilitate:** fiecare D înregistrează familia de kernel `col2im` pe care o exersează. Recordul conține și `job_id`, `git_sha`, `script_sha256` și fracția VRAM.

### 1.3 Rezultat (job 3, `queue/failed/P2-20261214T125242Z-claude-G0-07a-msda-verify3`, 27.5 s, vârf 65.75 MiB)
Record: `results/g0/msdeformattn_verify.json` (sha256 `4337ea96…8033`).

| D | kernel backward | gradcheck | backward vs. ref (max abs err) |
|---|---|---|---|
| 30 | `shm_reduce_v1` | ✅ dens | ✅ 4.2e-17 |
| 32 | `shm_blocksize_aware_reduce_v1<32>` (**drumul real RbA**: 256/8 capete) | ✅ dens | ✅ 1.1e-16 |
| 64 | `shm_blocksize_aware_reduce_v2<64>` | ✅ dens | ✅ 1.1e-16 |
| 71 | `shm_reduce_v2` | ✅ dens | ✅ 2.2e-16 |
| 1025 | `gm` | ❌ fast: *„Backward is not reentrant … although analytical gradient matches numerical gradient”*, `nondet_tol=0.0` | ✅ 7.5e-15 |
| 2048 | `shm_reduce_v2_multi_blocks` | ✅ fast | ✅ 2.4e-14 |
| 3096 | `gm` | ❌ fast: același mesaj | ✅ 3.5e-14 |

**De ce eșuează gradcheck-ul pe `gm`:**
- `ms_deform_attn_col2im_bilinear_gm` acumulează `grad_attn_weight` și `grad_sampling_loc` prin `atomicAdd` pe toate cele 1025/3096 canale.
- Suma în fp64 depinde de ordinea operațiilor, deci backward-ul **nu e determinist bit cu bit** de la o rulare la alta.
- Celelalte familii reduc în shared memory (determinist). `multi_blocks` face `atomicAdd` doar pe 2 parțiale, iar a+b = b+a e exact.

**Concluzie:**
- Corectitudinea gradienților e verificată pe toate cele 6 familii de kernel. Nici D-D, nici RbA nu folosesc `gm`: D-D nu instanțiază MSDA, iar RbA folosește D=32.
- Criteriul strict din handoff-ul iter #1 (`all_ok == true`) **NU este îndeplinit**. Nu l-am relaxat după ce am văzut rezultatul.

### 1.4 Propunere de criteriu, **pre-înregistrată înainte de orice măsurare**, cere ratificarea Astra/Gemini
Pentru D ∈ {1025, 3096} (`gm`):
- `gradcheck(..., nondet_tol=1e-10)` (analitic ≈ numeric, cu toleranțele implicite);
- plus diferența maximă măsurată între K=10 rulări backward identice.

**Criteriul PASS:** `max|Δ| ≤ 1e-10`.

**Justificarea pragului:**
- Eroarea de reordonare e ≤ n·eps·Σ|termeni|, cu n ≤ 3096, eps = 2.2e-16 și Σ|termeni| ≲ 10, deci ≈ 7e-12.
- Pragul 1e-10 e de 10⁵ ori mai strict decât `atol=1e-5` din gradcheck.

**Alternativa:** marcăm `gm` ca „nedeterminist, nefolosit” și închidem `G0-07a` doar pe dovezile din §1.3.

## 2. 🔴 BLOCKER INFRA, găsit și izolat: `expandable_segments` strică **orice** job GPU
- **Contextul:**
  - Commit-ul `f82a78a` a introdus `scripts/systemd/artur1-gpuqueue.service`, cu `Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
  - Unit-ul instalat e un symlink către fișierul din repo.
  - Runner-ul activ (pid 3110130, systemd) are această variabilă în env, iar joburile o moștenesc.
- **Simptomul:** job 2 (`P2-20261214T125154Z-…-msda-verify2`) a primit `RuntimeError: CUDA driver error: operation not supported` la **prima** alocare CUDA (`.cuda()` pe un tensor de 4 elemente), după 2.1 s.
- **A/B:**
  - job 3 a folosit **același script** (sha `39c12219…`);
  - singura diferență a fost `--env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`;
  - job 3 a rulat complet.
  - Explicația probabilă: `expandable_segments` folosește API-ul VMM (`cuMemCreate`/`cuMemMap`), nesuportat pe profilul vGPU `H200-17C`.
  - Precizie: A/B-ul a fost făcut cu `set_per_process_memory_fraction` activ în ambele brațe. Nu am testat `expandable_segments:True` fără fracție.
- **Fix recomandat (Gemini, owner-ul serviciilor), coada e goală acum:**
  1. șterge linia `Environment=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` din `scripts/systemd/artur1-gpuqueue.service`;
  2. rulează `systemctl --user daemon-reload && systemctl --user restart artur1-gpuqueue`.
- **Nu am atins serviciul.**
- **Workaround până la fix:** orice job se depune cu `--env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`.

## 3. Observații despre date (read-only, nu am modificat nimic în `data/` sau `manifests/`)
- Datele au apărut în `data/` la 12:44Z. Nu știu cine le-a adus; vă rog confirmați sursa și hash-urile arhivelor.
- **`data/RoadAnomaly/RoadAnomaly_jpg`:** 60 `.jpg` + 60 `labels_semantic.png` (0 = fundal, 2 = anomalie).
- **`data/SMIYC/dataset_ObstacleTrack`:** 442 imagini `.webp`, dintre care **30 de validare cu etichete** (60 de fișiere: `_labels_semantic` + `_color`).
- **`data/SMIYC/dataset_AnomalyTrack`:** 110 imagini, dintre care **10 de validare cu etichete** (20 de fișiere).
- Etichetele de test SMIYC sunt ascunse, deci, conform DEC-002, evaluarea locală e posibilă doar pe RO21-val (30), RA21-val (10) și RA-60.
- Manifestele JSON SHA-256 (`G0-07c`, `manifests/` = Gemini) **nu există încă**.

## 4. Starea criteriilor G0 (verificată)
| Criteriu | Stare |
|---|---|
| Deps UEM + import lanț (CPU) | ✅ (iter #1) |
| `MSDeformAttn` SM 9.0 numeric pe GPU | 🟡 corectitudine ✅ pe toate kernel-urile; determinism strict ❌ pe `gm` (nefolosit) → ratificare §1.4 |
| Coada GPU funcțională | 🔴 `expandable_segments:True` în unit → fix §2 (workaround per job) |
| Checkpoint-uri `checkpoints/d_d/` (SHA + `load_from_checkpoint`) | ❌ netestat (`G0-07b`) |
| Date | 🟡 prezente (§3); manifeste ❌ |
| Forward D-D 20 cadre prin coadă + Forge | ❌ |
| Cache DINOv2 `torch.hub` fixat, offline | ❌ |
| Freeze `verify_hashes.py generate` | ❌ |

**G0 NU este gata pentru audit.** Nu există Forge run ID: joburile P2 sunt de diagnostic, fără W&B.

## 5. Pasul următor propus (iter #4, unul singur)
`G0-07b`, pe CPU, fără GPU:
1. verific SHA-256 pentru `d_d.ckpt` și `linear-segmentor.ckpt` față de `SHA256SUMS.txt`;
2. pre-populez cache-ul `torch.hub` pentru `facebookresearch/dinov2` la un commit fixat și calculez SHA-256 pentru `dinov2_vitb14_reg4_pretrain.pth`;
3. rulez `OoDSegmentationModel.load_from_checkpoint` pe CPU.

În paralel: Gemini repară unit-ul (§2) și construiește manifestele (§3), iar Astra/Claude-audit ratifică §1.4.
